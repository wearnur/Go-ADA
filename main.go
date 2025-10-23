// main.go — Fyne desktop app using PulseAudio capture (parec) and ALSA playback (aplay).
// Push-to-Talk + Provider routing + Voice Engine switch (Gemini voice or ChatGPT TTS).
//
// Mic via `parec` @16k s16le mono -> Gemini Live (realtime input)
// Model audio via `aplay` @24k s16le mono (raw)
//
// ENV (same shell):
//   export GEMINI_API_KEY="..."
//   export OPENAI_API_KEY="..."        # for GPT routing + ChatGPT TTS
//   export ANTHROPIC_API_KEY="..."     # for Claude routing (optional)
//   export PULSE_SERVER=unix:/mnt/wslg/PulseServer
//   export DISPLAY=:0
//   export WAYLAND_DISPLAY=wayland-0
//   export XDG_RUNTIME_DIR=/mnt/wslg/runtime-dir
//
// Run: go run main.go
//
// NOTE: Audio pipeline (parec/aplay, sample rates, RDPSource) intentionally unchanged.

package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/exec"
	"strings"
	"sync"
	"time"

	"google.golang.org/genai"

	"fyne.io/fyne/v2"
	"fyne.io/fyne/v2/app"
	"fyne.io/fyne/v2/container"
	"fyne.io/fyne/v2/data/binding"
	"fyne.io/fyne/v2/layout"
	"fyne.io/fyne/v2/theme"
	"fyne.io/fyne/v2/widget"
)

// ---- Audio formats / constants (UNCHANGED) ----
const (
	MicRateHz     = 16000 // mic -> Gemini
	SpeakerRateHz = 24000 // Gemini/ChatGPT -> speakers
	Channels      = 1

	// Realtime mic MIME (PCM s16le 16kHz mono)
	MicMime = "audio/pcm;rate=16000"

	// parec/aplay raw flags
	PulsePcmFmtArg  = "s16le"
	PulseSourceName = "RDPSource" // confirmed correct on your machine

	// LOCKED exact model id to avoid policy validation errors
	ModelID = "gemini-2.5-flash-native-audio-preview-09-2025"
)

// ---- UI / app globals ----
var (
	// Conversation/diagnostic panel (copyable)
	logEntry        *widget.Entry // MultiLine, read-only feel (we call Disable), supports copy
	statusLabel     *widget.Label
	routeLabel      *widget.Label // shows provider selection
	voiceLabel      *widget.Label // shows voice engine selection
	apiKey          string
	fyneApp         fyne.App
	logBinding      binding.String
	scrollContainer *container.Scroll

	// talking state (push-to-talk)
	talking      bool
	talkingMutex sync.Mutex

	// model audio mute toggle
	muted      bool
	mutedMutex sync.Mutex

	// shutdown state
	shuttingDown  bool
	shutdownMutex sync.Mutex

	// live session pointer for Gemini speaking or text turns
	sessionMu   sync.RWMutex
	liveSession *genai.Session

	// provider selection for normal typed prompts
	providerMu       sync.RWMutex
	selectedProvider = "Gemini (voice)" // default

	// voice engine selection
	voiceEngineMu    sync.RWMutex
	selectedVoiceEng = "Gemini" // "Gemini" or "ChatGPT"

	// aplay stdin (shared for Gemini inline audio and ChatGPT TTS output)
	playInMu sync.Mutex
	playIn   io.WriteCloser

	// ChatGPT TTS queue
	ttsQueue chan string
)

// ---- Logging helper (fast UI update) ----
func updateLog(msg, sender string) {
	shutdownMutex.Lock()
	shouldSend := !shuttingDown
	shutdownMutex.Unlock()

	if logBinding == nil || !shouldSend {
		log.Printf("[%s] %s", sender, msg)
		return
	}

	var line string
	switch sender {
	case "ada":
		line = fmt.Sprintf("> A.D.A.: %s\n\n", msg)
	case "error":
		line = fmt.Sprintf("> SYSTEM ERROR: %s\n\n", msg)
	case "status":
		line = fmt.Sprintf("[%s] %s\n", time.Now().Format("15:04:05"), msg)
	default:
		line = fmt.Sprintf("%s\n", msg)
	}

	fyne.Do(func() {
		cur, _ := logBinding.Get()
		text := cur + line
		_ = logBinding.Set(text)
		if logEntry != nil {
			logEntry.SetText(text)     // immediate refresh
			logEntry.CursorRow = 1<<30 // naive scroll to bottom
			logEntry.Refresh()
		}
		if scrollContainer != nil {
			scrollContainer.Refresh()
			scrollContainer.ScrollToBottom()
		}
	})
}

// ---- Pulse capture: spawn `parec` and stream bytes (UNCHANGED) ----
func startPulseCapture() (io.Closer, <-chan []byte, <-chan error, error) {
	cmd := exec.Command("parec",
		"--latency-msec=50",
		"--rate", fmt.Sprint(MicRateHz),
		"--format", PulsePcmFmtArg,
		"--channels", fmt.Sprint(Channels),
		"--device", PulseSourceName,
	)
	if ps := os.Getenv("PULSE_SERVER"); ps != "" {
		cmd.Env = append(os.Environ(), "PULSE_SERVER="+ps)
	}

	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, nil, nil, fmt.Errorf("parec StdoutPipe: %w", err)
	}
	stderr, err := cmd.StderrPipe()
	if err != nil {
		return nil, nil, nil, fmt.Errorf("parec StderrPipe: %w", err)
	}
	if err := cmd.Start(); err != nil {
		return nil, nil, nil, fmt.Errorf("start parec: %w", err)
	}
	updateLog("Pulse capture started (parec).", "status")

	errCh := make(chan error, 1)
	outCh := make(chan []byte, 8)

	// stderr logger
	go func() {
		sc := bufio.NewScanner(stderr)
		for sc.Scan() {
			updateLog("[parec] "+sc.Text(), "status")
		}
	}()

	// stdout reader → byte channel
	go func() {
		defer close(outCh)
		buf := make([]byte, 4096)
		for {
			n, rerr := stdout.Read(buf)
			if n > 0 {
				cp := make([]byte, n)
				copy(cp, buf[:n])
				select {
				case outCh <- cp:
				case <-time.After(1 * time.Second):
					log.Println("Warning: Pulse capture channel blocked.")
				}
			}
			if rerr != nil {
				if rerr != io.EOF {
					errCh <- fmt.Errorf("parec read: %w", rerr)
				}
				return
			}
		}
	}()

	return &procCloser{cmd: cmd}, outCh, errCh, nil
}

type procCloser struct{ cmd *exec.Cmd }

func (p *procCloser) Close() error {
	if p.cmd == nil || p.cmd.Process == nil {
		return nil
	}
	updateLog("Closing process: "+p.cmd.Path, "status")
	_ = p.cmd.Process.Signal(os.Interrupt)
	done := make(chan struct{})
	go func() { _ = p.cmd.Wait(); close(done) }()
	select {
	case <-done:
		updateLog("Process closed gracefully: "+p.cmd.Path, "status")
	case <-time.After(1 * time.Second):
		updateLog("Forcing process kill: "+p.cmd.Path, "status")
		_ = p.cmd.Process.Kill()
		<-done
	}
	p.cmd = nil
	return nil
}

// ---- ALSA playback: spawn `aplay` and keep stdin for writes (UNCHANGED) ----
func startAplayPlayback() (io.WriteCloser, io.Closer, error) {
	cmd := exec.Command("aplay",
		"-q",
		"-t", "raw",
		"-f", "S16_LE",
		"-r", fmt.Sprint(SpeakerRateHz),
		"-c", fmt.Sprint(Channels),
		"-",
	)

	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, nil, fmt.Errorf("aplay StdinPipe: %w", err)
	}
	stderr, err := cmd.StderrPipe()
	if err != nil {
		_ = stdin.Close()
		return nil, nil, fmt.Errorf("aplay StderrPipe: %w", err)
	}
	if err := cmd.Start(); err != nil {
		_ = stdin.Close()
		return nil, nil, fmt.Errorf("start aplay: %w", err)
	}
	updateLog("ALSA playback started (aplay).", "status")

	// stderr logger
	go func() {
		sc := bufio.NewScanner(stderr)
		for sc.Scan() {
			updateLog("[aplay] "+sc.Text(), "status")
		}
	}()

	return stdin, &procCloser{cmd: cmd}, nil
}

// ---- Push-to-Talk helpers ----
func setTalking(v bool) {
	talkingMutex.Lock()
	already := (talking == v)
	talking = v
	talkingMutex.Unlock()
	if already {
		return
	}
	if v {
		updateLog("Talking ON.", "status")
	} else {
		updateLog("Talking OFF.", "status")
	}
	fyne.Do(func() {
		if statusLabel != nil {
			if v {
				statusLabel.SetText("Status: Talking")
			} else if isMuted() {
				statusLabel.SetText("Status: Muted")
			} else {
				statusLabel.SetText("Status: Idle")
			}
		}
	})
}
func isTalking() bool {
	talkingMutex.Lock()
	defer talkingMutex.Unlock()
	return talking
}

// ---- Mute helpers ----
func setMuted(v bool) {
	mutedMutex.Lock()
	muted = v
	mutedMutex.Unlock()
}
func isMuted() bool {
	mutedMutex.Lock()
	defer mutedMutex.Unlock()
	return muted
}

// ---- Provider helpers ----
func setProvider(name string) {
	providerMu.Lock()
	selectedProvider = name
	providerMu.Unlock()
	if routeLabel != nil {
		fyne.Do(func() { routeLabel.SetText("Route: " + name) })
	}
}
func getProvider() string {
	providerMu.RLock()
	defer providerMu.RUnlock()
	return selectedProvider
}

// ---- Voice engine helpers ----
func setVoiceEngine(name string) {
	voiceEngineMu.Lock()
	selectedVoiceEng = name
	voiceEngineMu.Unlock()
	if voiceLabel != nil {
		fyne.Do(func() { voiceLabel.SetText("Voice: " + name) })
	}
}
func getVoiceEngine() string {
	voiceEngineMu.RLock()
	defer voiceEngineMu.RUnlock()
	return selectedVoiceEng
}

// ---- OpenAI Chat (/gpt) ----
type openAIChatReq struct {
	Model       string              `json:"model"`
	Messages    []map[string]string `json:"messages"`
	Temperature float32             `json:"temperature,omitempty"`
}
type openAIChatResp struct {
	Choices []struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
	} `json:"choices"`
}
func callOpenAI(ctx context.Context, prompt string) (string, error) {
	key := os.Getenv("OPENAI_API_KEY")
	if key == "" {
		return "", fmt.Errorf("OPENAI_API_KEY is not set")
	}
	reqBody := openAIChatReq{
		Model: "gpt-4o-mini",
		Messages: []map[string]string{
			{"role": "system", "content": "You are a concise software assistant. Provide a clear, correct answer."},
			{"role": "user", "content": prompt},
		},
	}
	b, _ := json.Marshal(reqBody)

	httpReq, _ := http.NewRequestWithContext(ctx, "POST", "https://api.openai.com/v1/chat/completions", bytes.NewReader(b))
	httpReq.Header.Set("Authorization", "Bearer "+key)
	httpReq.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(httpReq)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 300 {
		data, _ := io.ReadAll(resp.Body)
		return "", fmt.Errorf("openai http %d: %s", resp.StatusCode, string(data))
	}
	var out openAIChatResp
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return "", err
	}
	if len(out.Choices) == 0 {
		return "", fmt.Errorf("openai: empty response")
	}
	return strings.TrimSpace(out.Choices[0].Message.Content), nil
}

// ---- Anthropic Messages (/claude) ----
type anthropicMsgReq struct {
	Model     string                   `json:"model"`
	MaxTokens int                      `json:"max_tokens"`
	Messages  []map[string]interface{} `json:"messages"`
}
type anthropicMsgResp struct {
	Content []struct {
		Text string `json:"text"`
	} `json:"content"`
}
func callAnthropic(ctx context.Context, prompt string) (string, error) {
	key := os.Getenv("ANTHROPIC_API_KEY")
	if key == "" {
		return "", fmt.Errorf("ANTHROPIC_API_KEY is not set")
	}
	// Use your confirmed model ID here:
	reqBody := anthropicMsgReq{
		Model:     "claude-sonnet-4-5-20250929",
		MaxTokens: 1024,
		Messages: []map[string]interface{}{
			{"role": "user", "content": prompt},
		},
	}
	b, _ := json.Marshal(reqBody)
	httpReq, _ := http.NewRequestWithContext(ctx, "POST", "https://api.anthropic.com/v1/messages", bytes.NewReader(b))
	httpReq.Header.Set("x-api-key", key)
	httpReq.Header.Set("anthropic-version", "2023-06-01")
	httpReq.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(httpReq)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 300 {
		data, _ := io.ReadAll(resp.Body)
		return "", fmt.Errorf("anthropic http %d: %s", resp.StatusCode, string(data))
	}
	var out anthropicMsgResp
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return "", err
	}
	if len(out.Content) == 0 {
		return "", fmt.Errorf("anthropic: empty response")
	}
	return strings.TrimSpace(out.Content[0].Text), nil
}

// ---- OpenAI TTS → PCM24k (for ChatGPT voice engine) ----
type openAITTSReq struct {
	Model       string `json:"model"`
	Input       string `json:"input"`
	Voice       string `json:"voice"`
	Format      string `json:"format,omitempty"`       // "pcm"
	SampleRate  int    `json:"sample_rate,omitempty"`  // 24000
}
func synthesizeOpenAITTS(text string) ([]byte, error) {
	key := os.Getenv("OPENAI_API_KEY")
	if key == "" {
		return nil, fmt.Errorf("OPENAI_API_KEY is not set")
	}
	req := openAITTSReq{
		Model:      "gpt-4o-mini-tts", // lightweight TTS; adjust if your org uses a different TTS model
		Input:      text,
		Voice:      "alloy",           // choose a voice you like
		Format:     "pcm",             // request raw PCM
		SampleRate: SpeakerRateHz,     // 24000 to match aplay
	}
	body, _ := json.Marshal(req)
	httpReq, _ := http.NewRequest("POST", "https://api.openai.com/v1/audio/speech", bytes.NewReader(body))
	httpReq.Header.Set("Authorization", "Bearer "+key)
	httpReq.Header.Set("Content-Type", "application/json")

	resp, err := http.DefaultClient.Do(httpReq)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= 300 {
		data, _ := io.ReadAll(resp.Body)
		return nil, fmt.Errorf("openai tts http %d: %s", resp.StatusCode, string(data))
	}
	// Response is raw audio (pcm) bytes.
	audio, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	return audio, nil
}

// Queue + worker to serialize ChatGPT TTS playback
func startTTSWorker(ctx context.Context) {
	ttsQueue = make(chan string, 16)
	go func() {
		for {
			select {
			case <-ctx.Done():
				return
			case text, ok := <-ttsQueue:
				if !ok {
					return
				}
				if strings.TrimSpace(text) == "" {
					continue
				}
				audio, err := synthesizeOpenAITTS(text)
				if err != nil {
					updateLog("TTS error: "+err.Error(), "error")
					continue
				}
				// Write to aplay
				playInMu.Lock()
				p := playIn
				playInMu.Unlock()
				if p == nil {
					updateLog("TTS error: audio sink not ready", "error")
					continue
				}
				if _, werr := p.Write(audio); werr != nil {
					updateLog("aplay write (TTS) error: "+werr.Error(), "error")
				}
			}
		}
	}()
}

// Speak text via selected voice engine
func speakText(text string) {
	switch getVoiceEngine() {
	case "ChatGPT":
		// queue to TTS worker
		if ttsQueue != nil {
			select {
			case ttsQueue <- text:
			default:
				// queue full; drop oldest behavior would need a ring buffer; for now log
				updateLog("TTS queue full; dropping utterance", "status")
			}
		}
	default: // Gemini
		speakViaGemini(text)
	}
}

// ---- Ask Gemini Live to speak text (used when voice engine = Gemini) ----
func speakViaGemini(text string) {
	sessionMu.RLock()
	s := liveSession
	sessionMu.RUnlock()
	if s == nil {
		updateLog("No live session to speak routed text.", "status")
		return
	}
	msg := fmt.Sprintf("Please read aloud exactly the following text and nothing else:\n%s", text)
	err := s.SendClientContent(genai.LiveClientContentInput{
		Turns: []*genai.Content{
			{
				Role: "user",
				Parts: []*genai.Part{
					{Text: msg},
				},
			},
		},
		TurnComplete: genai.Ptr(true),
	})
	if err != nil {
		updateLog("Gemini speak send error: "+err.Error(), "error")
	}
}

// ---- Slash & routing helpers ----
func handleSlashCommand(ctx context.Context, raw string) {
	line := strings.TrimSpace(raw)
	switch {
	case strings.HasPrefix(strings.ToLower(line), "/gpt "):
		user := strings.TrimSpace(line[5:])
		if user == "" {
			updateLog("Usage: /gpt <question or code>", "status")
			return
		}
		updateLog("You (GPT): "+user, "status")
		go func() {
			ans, err := callOpenAI(ctx, user)
			if err != nil {
				updateLog("GPT error: "+err.Error(), "error")
				return
			}
			updateLog("GPT: "+ans, "ada")
			// speak via selected engine
			speakText(ans)
		}()

	case strings.HasPrefix(strings.ToLower(line), "/claude "):
		user := strings.TrimSpace(line[len("/claude "):])
		if user == "" {
			updateLog("Usage: /claude <question or code>", "status")
			return
		}
		updateLog("You (Claude): "+user, "status")
		go func() {
			ans, err := callAnthropic(ctx, user)
			if err != nil {
				updateLog("Claude error: "+err.Error(), "error")
				return
			}
			updateLog("Claude: "+ans, "ada")
			speakText(ans)
		}()

	default:
		routeNormalText(ctx, line)
	}
}

func routeNormalText(ctx context.Context, line string) {
	prov := getProvider()
	updateLog("You: "+line, "status")

	switch prov {
	case "GPT (text→Gemini voice)", "GPT":
		go func() {
			ans, err := callOpenAI(ctx, line)
			if err != nil {
				updateLog("GPT error: "+err.Error(), "error")
				return
			}
			updateLog("GPT: "+ans, "ada")
			speakText(ans)
		}()
	case "Claude (text→Gemini voice)", "Claude":
		go func() {
			ans, err := callAnthropic(ctx, line)
			if err != nil {
				updateLog("Claude error: "+err.Error(), "error")
				return
			}
			updateLog("Claude: "+ans, "ada")
			speakText(ans)
		}()
	default: // Gemini (voice)
		sessionMu.RLock()
		s := liveSession
		sessionMu.RUnlock()
		if s == nil {
			updateLog("No active Live session.", "error")
			return
		}
		go func() {
			err := s.SendClientContent(genai.LiveClientContentInput{
				Turns: []*genai.Content{
					{
						Role: "user",
						Parts: []*genai.Part{
							{Text: line},
						},
					},
				},
				TurnComplete: genai.Ptr(true),
			})
			if err != nil {
				updateLog("Text turn send error: "+err.Error(), "error")
			}
		}()
	}
}

// ---- AI core ----
func runAICore(appCtx context.Context, talkOnBtn, talkOffBtn *widget.Button, inputEntry *widget.Entry) {
	connectCtx, cancelConnect := context.WithTimeout(appCtx, 20*time.Second)
	defer cancelConnect()

	updateLog("Creating Gemini client...", "status")
	client, err := genai.NewClient(connectCtx, &genai.ClientConfig{APIKey: apiKey})
	if err != nil {
		updateLog(fmt.Sprintf("Error: create Google AI client: %v", err), "error")
		return
	}
	updateLog("Gemini client created.", "status")

	updateLog("Connecting Live session...", "status")
	// Keep audio modality ON; we’ll decide locally whether to play Gemini audio based on voice engine.
	session, err := client.Live.Connect(connectCtx, ModelID, &genai.LiveConnectConfig{
		ResponseModalities: []genai.Modality{genai.ModalityAudio},
		SpeechConfig: &genai.SpeechConfig{
			VoiceConfig: &genai.VoiceConfig{
				PrebuiltVoiceConfig: &genai.PrebuiltVoiceConfig{VoiceName: "Kore"},
			},
		},
	})
	if err != nil {
		updateLog(fmt.Sprintf("Error: Live connection failed: %v", err), "error")
		return
	}
	defer session.Close()
	sessionMu.Lock()
	liveSession = session
	sessionMu.Unlock()
	updateLog("Live session started ✅", "status")

	// Playback sink (aplay)
	pIn, playCloser, err := startAplayPlayback()
	if err != nil {
		updateLog(fmt.Sprintf("Playback init error: %v", err), "error")
		return
	}
	playInMu.Lock()
	playIn = pIn
	playInMu.Unlock()
	defer func() {
		playInMu.Lock()
		playIn = nil
		playInMu.Unlock()
		_ = playCloser.Close()
	}()

	// Start TTS worker for ChatGPT engine
	startTTSWorker(appCtx)

	// Capture (mic → model)
	recCloser, micCh, micErrCh, err := startPulseCapture()
	if err != nil {
		updateLog(fmt.Sprintf("Capture init error: %v", err), "error")
		return
	}
	defer recCloser.Close()

	errCh := make(chan error, 2)
	var wg sync.WaitGroup

	// Enable buttons and input now that session is live and wire handlers
	fyne.Do(func() {
		talkOnBtn.Enable()
		talkOffBtn.Enable()
		inputEntry.Enable()

		talkOnBtn.OnTapped = func() { setTalking(true) }
		talkOffBtn.OnTapped = func() { setTalking(false) }
	})

	// Receive loop (model → audio + text to log)
	wg.Add(1)
	go func() {
		defer wg.Done()
		updateLog("Starting receive loop...", "status")
		for {
			select {
			case <-appCtx.Done():
				updateLog("Receive loop cancelled.", "status")
				return
			default:
				resp, rerr := session.Receive()
				if rerr != nil {
					if appCtx.Err() == context.Canceled || strings.Contains(rerr.Error(), "context canceled") {
						updateLog("Receive loop context cancelled.", "status")
						return
					}
					if rerr != io.EOF {
						errCh <- fmt.Errorf("session.Receive: %w", rerr)
					}
					return
				}

				if resp.ServerContent != nil && resp.ServerContent.ModelTurn != nil {
					for _, p := range resp.ServerContent.ModelTurn.Parts {
						if p.Text != "" {
							updateLog(p.Text, "ada")
							// If user chose ChatGPT voice, speak text via TTS instead of Gemini audio
							if getVoiceEngine() == "ChatGPT" && !isMuted() {
								// queue the text for TTS
								speakText(p.Text)
							}
						}
						if inline := p.InlineData; inline != nil && len(inline.Data) > 0 {
							// Only play Gemini inline audio if voice engine is Gemini
							if getVoiceEngine() == "Gemini" && !isMuted() {
								playInMu.Lock()
								p := playIn
								playInMu.Unlock()
								if p != nil {
									if _, werr := p.Write(inline.Data); werr != nil {
										updateLog("aplay write error: "+werr.Error(), "error")
										if strings.Contains(strings.ToLower(werr.Error()), "broken pipe") {
											return
										}
										errCh <- fmt.Errorf("aplay write: %w", werr)
										return
									}
								}
							}
						}
					}
				} else if resp.GoAway != nil {
					updateLog("Gemini GoAway message received (connection closing).", "error")
					return
				} else if resp.SetupComplete != nil {
					updateLog("Live API Setup Complete.", "status")
				}
			}
		}
	}()

	// Send loop (mic → model), gated by push-to-talk
	wg.Add(1)
	go func() {
		defer wg.Done()
		updateLog("Starting send loop (Push-to-Talk)…", "status")
		for {
			select {
			case <-appCtx.Done():
				updateLog("Send loop cancelled.", "status")
				return
			case b, ok := <-micCh:
				if !ok {
					updateLog("Microphone stream closed.", "status")
					return
				}
				if len(b) == 0 || !isTalking() {
					continue
				}
				if err := session.SendRealtimeInput(genai.LiveRealtimeInput{
					Audio: &genai.Blob{Data: b, MIMEType: MicMime}, // "audio/pcm;rate=16000"
				}); err != nil {
					if appCtx.Err() == context.Canceled || strings.Contains(err.Error(), "context canceled") {
						updateLog("Send loop context cancelled.", "status")
						return
					}
					updateLog("SendRealtimeInput error: "+err.Error(), "error")
					errCh <- fmt.Errorf("SendRealtimeInput: %w", err)
					return
				}
			case e := <-micErrCh:
				if e != nil {
					errCh <- e
					return
				}
			}
		}
	}()

	// Wait for first fatal error or cancellation
	select {
	case finalErr := <-errCh:
		updateLog(fmt.Sprintf("Fatal AI Core Error: %v", finalErr), "error")
	case <-appCtx.Done():
		updateLog("AI Core shutting down due to application exit.", "status")
	}

	cancelConnect()
	recCloser.Close()
	wg.Wait()

	// clear global session pointer
	sessionMu.Lock()
	liveSession = nil
	sessionMu.Unlock()

	updateLog("AI Core finished.", "status")
}

// ---- Main / UI ----
func main() {
	apiKey = os.Getenv("GEMINI_API_KEY")
	if apiKey == "" {
		log.Fatal("GEMINI_API_KEY environment variable not set. Please set it before running.")
	}
	if _, err := exec.LookPath("parec"); err != nil {
		log.Fatalf("'parec' not found. Install pulseaudio-utils: sudo apt-get install pulseaudio-utils")
	}
	if _, err := exec.LookPath("aplay"); err != nil {
		log.Fatalf("'aplay' not found. Install alsa-utils: sudo apt-get install alsa-utils")
	}

	fyneApp = app.New()
	fyneApp.Settings().SetTheme(theme.DarkTheme())

	window := fyneApp.NewWindow("A.D.A. - Advanced Digital Assistant")
	window.Resize(fyne.NewSize(1040, 780))

	logBinding = binding.NewString()
	_ = logBinding.Set("Welcome to A.D.A. — Type and press Enter. Use /gpt or /claude to route. Provider controls normal prompts; Voice engine controls speech.\n")

	// Conversation/diagnostic panel (copyable)
	logEntry = widget.NewMultiLineEntry()
	logEntry.SetText("Welcome to A.D.A. — Type and press Enter. Use /gpt or /claude to route. Provider controls normal prompts; Voice engine controls speech.\n")
	logEntry.SetMinRowsVisible(20)
	logEntry.Wrapping = fyne.TextWrapWord
	logEntry.Disable() // read-only feel (but selectable/copyable)

	scroll := container.NewScroll(logEntry)
	scroll.SetMinSize(fyne.NewSize(0, 520))
	scrollContainer = scroll

	statusLabel = widget.NewLabel("Status: Idle")
	statusLabel.Alignment = fyne.TextAlignCenter
	statusLabel.TextStyle.Bold = true

	// Controls
	talkOnBtn := widget.NewButton("Start Talking", func() {})
	talkOffBtn := widget.NewButton("Stop Talking", func() {})
	talkOnBtn.Disable()
	talkOffBtn.Disable()

	muteCheck := widget.NewCheck("Mute Model", func(v bool) {
		setMuted(v)
		fyne.Do(func() {
			if statusLabel != nil {
				if v {
					statusLabel.SetText("Status: Muted")
				} else if isTalking() {
					statusLabel.SetText("Status: Talking")
				} else {
					statusLabel.SetText("Status: Idle")
				}
			}
		})
	})
	muteCheck.SetChecked(false)

	// Provider dropdown
	providerSelect := widget.NewSelect(
		[]string{"Gemini (voice)", "GPT (text→voice)", "Claude (text→voice)"},
		func(s string) { setProvider(s) },
	)
	providerSelect.SetSelected(selectedProvider)
	routeLabel = widget.NewLabel("Route: " + selectedProvider)

	// Voice engine dropdown
	voiceSelect := widget.NewSelect(
		[]string{"Gemini", "ChatGPT"},
		func(s string) { setVoiceEngine(s) },
	)
	voiceSelect.SetSelected(selectedVoiceEng)
	voiceLabel = widget.NewLabel("Voice: " + selectedVoiceEng)

	// Text entry with Enter-to-send
	inputEntry := widget.NewEntry()
	inputEntry.SetPlaceHolder("Type a message and press Enter...  (/gpt, /claude supported)")
	inputEntry.Disable()
	inputEntry.OnSubmitted = func(text string) {
		t := strings.TrimSpace(text)
		if t == "" {
			return
		}
		inputEntry.SetText("")
		handleSlashCommand(context.Background(), t)
	}

	controls := container.NewHBox(
		talkOnBtn,
		talkOffBtn,
		muteCheck,
		widget.NewSeparator(),
		widget.NewLabel("Provider:"),
		providerSelect,
		routeLabel,
		widget.NewSeparator(),
		widget.NewLabel("Voice Engine:"),
		voiceSelect,
		voiceLabel,
	)

	content := container.New(layout.NewVBoxLayout(),
		scroll,
		inputEntry,
		widget.NewSeparator(),
		controls,
		widget.NewSeparator(),
		container.NewHBox(layout.NewSpacer(), statusLabel, layout.NewSpacer()),
	)
	window.SetContent(content)

	// Keep Entry in sync with binding (source of truth)
	logBinding.AddListener(binding.NewDataListener(func() {
		fullLog, _ := logBinding.Get()
		fyne.Do(func() {
			logEntry.SetText(fullLog)
			logEntry.CursorRow = 1<<30
			logEntry.Refresh()
			scrollContainer.Refresh()
			scrollContainer.ScrollToBottom()
		})
	}))

	appCtx, cancelApp := context.WithCancel(context.Background())
	window.SetOnClosed(func() {
		shutdownMutex.Lock()
		shuttingDown = true
		shutdownMutex.Unlock()
		updateLog("Window closed, shutting down AI Core...", "status")
		cancelApp()
	})

	window.Show()
	go runAICore(appCtx, talkOnBtn, talkOffBtn, inputEntry)
	fyneApp.Run()
	log.Println("Fyne application exited.")
	time.Sleep(500 * time.Millisecond)
}
