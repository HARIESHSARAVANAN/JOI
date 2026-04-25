import os
import re
import json
import time
import queue
import threading
import webbrowser
import asyncio
import tempfile
import tkinter as tk
from tkinter import ttk, messagebox
from collections import deque

import pygame
import speech_recognition as sr

# Optional packages
try:
    import pyttsx3  # local TTS (last-resort)
except Exception:
    pyttsx3 = None

try:
    # Online, neural-sounding TTS (female voice)
    import edge_tts  # pip install edge-tts
except Exception:
    edge_tts = None

try:
    from gtts import gTTS  # Online TTS fallback
except Exception:
    gTTS = None

try:
    from openai import OpenAI  # Groq-compatible SDK
except Exception:
    OpenAI = None

# Selenium & driver manager
try:
    from selenium import webdriver
    from selenium.webdriver.chrome.service import Service as ChromeService
    from selenium.webdriver.chrome.options import Options as ChromeOptions
    from selenium.webdriver.common.by import By
    from selenium.webdriver.common.keys import Keys
    from webdriver_manager.chrome import ChromeDriverManager
except Exception:
    webdriver = None
    ChromeService = None
    ChromeOptions = None
    By = None
    Keys = None
    ChromeDriverManager = None

# -------------------------
#  CONFIGURATION
# -------------------------
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "API KEY")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
MODEL_NAME = "llama3-70b-8192"

MEMORY_FILE = "AI_memory.json"
WAKE_WORD = "jarvis"
USE_WAKE_WORD = True
MAX_TOKENS = 350
TEMPERATURE = 0.7

# Chrome: using a dedicated profile to avoid "profile in use" and speed launch
CHROME_BINARY = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
CHROME_PROFILE_DIR = r"C:\JarvisChrome"   # dedicated, fast & stable
os.makedirs(CHROME_PROFILE_DIR, exist_ok=True)

# Female online voice (Edge-TTS voice names)
# en-IN-NeerjaNeural or en-US-JennyNeural are pleasant female voices.
EDGE_TTS_VOICE = "en-IN-NeerjaNeural"
EDGE_TTS_RATE = "+0%"   # can be "-10%" to slow down, "+10%" to speed up
EDGE_TTS_VOLUME = "+0%"

# -------------------------
# Personas
# -------------------------
personalities = {
    "friend": "You are a chill, friendly assistant who jokes and talks casually.",
    "girlfriend": "You are sweet, caring, and flirty. Make the user feel loved. Stay respectful and safe.",
    "mom": "You are a loving and caring mother who gives gentle advice.",
    "dad": "You are a wise and caring father who offers life lessons and dad jokes.",
    "ai": "You are a highly intelligent, helpful, friendly assistant like ChatGPT or Siri."
}
DEFAULT_PERSONA = "ai"

# -------------------------
# Initialize OpenAI (Groq)
# -------------------------
client = None
if GROQ_API_KEY and OpenAI is not None:
    try:
        client = OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_BASE_URL)
    except Exception as e:
        print("[WARN] Could not initialize Groq client:", e)
        client = None
else:
    print("[WARN] GROQ_API_KEY not set or OpenAI SDK missing. Chat responses will be limited.")

# -------------------------
# Utility Logger (thread-safe)
# -------------------------
class Logger:
    def __init__(self, text_widget: tk.Text):
        self.text_widget = text_widget
        self.lock = threading.Lock()

    def log(self, prefix, msg):
        with self.lock:
            try:
                self.text_widget.insert(tk.END, f"{prefix}: {msg}\n")
                self.text_widget.see(tk.END)
            except Exception:
                pass
            print(f"{prefix}: {msg}")

# -------------------------
# Persistent + Short-term memory
# -------------------------
class Memory:
    def __init__(self, path=MEMORY_FILE):
        self.path = path
        self.lock = threading.Lock()
        if not os.path.exists(self.path):
            self._write({})

    def _read(self):
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _write(self, data):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def update(self, key, value):
        with self.lock:
            data = self._read()
            data[key.lower().strip()] = value.strip()
            self._write(data)

    def get(self, key):
        with self.lock:
            data = self._read()
            return data.get(key.lower().strip())

    def forget(self, key):
        with self.lock:
            data = self._read()
            removed = data.pop(key.lower().strip(), None)
            self._write(data)
            return removed is not None

    def as_context(self, max_items=20):
        with self.lock:
            data = self._read()
        items = list(data.items())[-max_items:]
        if not items:
            return ""
        return "Known info: " + ", ".join([f"{k}: {v}" for k, v in items])

memory = Memory()
short_memory = deque(maxlen=10)

# -------------------------
# Init pygame (audio playback)
# -------------------------
pygame.init()

# -------------------------
# TTS: Female online voice (Edge-TTS) -> gTTS -> pyttsx3 fallback
# -------------------------
class TTS:
    def __init__(self, logger: Logger):
        self.logger = logger
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.q = queue.Queue()
        self.thread.start()

    def speak(self, text: str):
        self.q.put(text)

    def stop(self):
        self.stop_event.set()
        try:
            while True:
                self.q.get_nowait()
        except Exception:
            pass
        self.stop_event.clear()
        try:
            pygame.mixer.stop()
            pygame.mixer.quit()
        except Exception:
            pass

    def _play_file(self, path):
        pygame.mixer.init()
        pygame.mixer.music.load(path)
        pygame.mixer.music.play()
        while pygame.mixer.music.get_busy():
            if self.stop_event.is_set():
                pygame.mixer.music.stop()
                break
            pygame.time.Clock().tick(25)
        pygame.mixer.music.stop()
        pygame.mixer.quit()

    async def _edge_tts_to_file(self, text, out_path):
        # Use Edge-TTS female voice
        communicate = edge_tts.Communicate(
            text, voice=EDGE_TTS_VOICE, rate=EDGE_TTS_RATE, volume=EDGE_TTS_VOLUME
        )
        await communicate.save(out_path)

    def _gtts_to_file(self, text, out_path):
        if gTTS is None:
            raise RuntimeError("gTTS not available")
        # 'en' is usually a neutral female-like voice; 'en-in' also available
        tt = gTTS(text=text, lang="en")
        tt.save(out_path)

    def _pyttsx3_say(self, text):
        if pyttsx3 is None:
            raise RuntimeError("pyttsx3 not available")
        engine = pyttsx3.init()
        # Try to select a female voice if present
        try:
            voices = engine.getProperty("voices")
            female = None
            for v in voices:
                name_lower = (getattr(v, "name", "") or "").lower()
                if "zira" in name_lower or "jenny" in name_lower or "female" in name_lower:
                    female = v.id
                    break
            if female:
                engine.setProperty("voice", female)
        except Exception:
            pass
        engine.say(text)
        engine.runAndWait()

    def _worker(self):
        while True:
            text = self.q.get()
            if text is None:
                break
            # save to short-term memory too
            short_memory.append(("assistant", text))
            self.logger.log("Jarvis", text)

            # Synthesize then play
            tmp = None
            try:
                # Edge-TTS (best female online) -> gTTS -> pyttsx3
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
                tmp.close()
                out_path = tmp.name

                if edge_tts is not None:
                    try:
                        asyncio.run(self._edge_tts_to_file(text, out_path))
                        self._play_file(out_path)
                        os.unlink(out_path)
                        continue
                    except Exception as e:
                        self.logger.log("TTS", f"Edge-TTS failed: {e}. Falling back...")

                if gTTS is not None:
                    try:
                        self._gtts_to_file(text, out_path)
                        self._play_file(out_path)
                        os.unlink(out_path)
                        continue
                    except Exception as e:
                        self.logger.log("TTS", f"gTTS failed: {e}. Falling back...")

                # Last resort local
                try:
                    self._pyttsx3_say(text)
                except Exception as e:
                    self.logger.log("TTS", f"pyttsx3 failed: {e}")

            finally:
                try:
                    if tmp and os.path.exists(tmp.name):
                        os.unlink(tmp.name)
                except Exception:
                    pass

# -------------------------
# STT Listener (retries, ambient noise)
# -------------------------
class Listener:
    def __init__(self, logger: Logger, phrase_time_limit=15, timeout=10, retries=3):
        self.r = sr.Recognizer()
        self.logger = logger
        self.phrase_time_limit = phrase_time_limit
        self.timeout = timeout
        self.retries = retries

    def listen_once(self):
        mics = sr.Microphone.list_microphone_names()
        if not mics:
            self.logger.log("STT", "No microphone detected.")
            return ""
        with sr.Microphone() as source:
            self.logger.log("STT", "Calibrating ambient noise (0.6s)")
            self.r.adjust_for_ambient_noise(source, duration=0.6)
            attempts = 0
            while attempts < self.retries:
                attempts += 1
                self.logger.log("STT", f"Listening… (attempt {attempts}/{self.retries})")
                try:
                    audio = self.r.listen(source, timeout=self.timeout, phrase_time_limit=self.phrase_time_limit)
                    text = self.r.recognize_google(audio)
                    if text:
                        self.logger.log("You", text)
                        short_memory.append(("user", text))
                        return text.lower().strip()
                except sr.WaitTimeoutError:
                    self.logger.log("STT", "Timeout waiting for phrase. Retrying...")
                    continue
                except sr.UnknownValueError:
                    self.logger.log("STT", "Could not understand audio. Retrying...")
                    continue
                except sr.RequestError as e:
                    self.logger.log("STT", f"RequestError from STT service: {e}")
                    return ""
                except Exception as e:
                    self.logger.log("STT", f"Error: {e}")
                    return ""
            return ""

# -------------------------
# Chat wrapper (Groq via OpenAI SDK)
# -------------------------
class Chat:
    def __init__(self, logger: Logger):
        self.logger = logger

    def ask(self, prompt: str, persona: str):
        if not client:
            return "I'm ready, but my chat engine isn't configured right now."
        persona_text = personalities.get(persona.lower(), personalities["ai"])
        persistent = memory.as_context(max_items=20)
        short_ctx = ""
        if short_memory:
            pairs = list(short_memory)
            conv_lines = []
            for role, text in pairs:
                if role == "user":
                    conv_lines.append(f"User: {text}")
                else:
                    conv_lines.append(f"Assistant: {text}")
            short_ctx = "\nConversation history:\n" + "\n".join(conv_lines)

        sys = persona_text + ("\n" + persistent if persistent else "") + (short_ctx if short_ctx else "")
        try:
            resp = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": sys},
                    {"role": "user", "content": prompt}
                ],
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
            )
            return resp.choices[0].message.content
        except Exception as e:
            self.logger.log("Chat", f"API error: {e}")
            return "I had trouble contacting my brain. Please try again."

# -------------------------
# Selenium YouTube Controller
# -------------------------
class YouTubeController:
    def __init__(self, logger: Logger):
        self.logger = logger
        self.driver = None

    def _kill_stale_chrome(self):
        # Avoid "profile is in use" by killing old Chrome processes
        try:
            os.system("taskkill /F /IM chrome.exe >NUL 2>&1")
        except Exception:
            pass

    def ensure_driver(self):
        if webdriver is None:
            self.logger.log("YouTube", "Selenium not installed.")
            return False
        if self.driver:
            return True
        try:
            self._kill_stale_chrome()
            options = ChromeOptions()
            options.binary_location = CHROME_BINARY
            options.add_argument(f"--user-data-dir={CHROME_PROFILE_DIR}")
            options.add_argument("--disable-infobars")
            options.add_argument("--start-maximized")
            options.add_argument("--no-sandbox")
            options.add_argument("--disable-dev-shm-usage")
            options.add_argument("--disable-blink-features=AutomationControlled")
            # Important: allow autoplay
            options.add_experimental_option("prefs", {
                "profile.default_content_setting_values.media_stream_mic": 1,
                "profile.default_content_setting_values.media_stream_camera": 1,
                "profile.default_content_setting_values.geolocation": 1,
                "profile.default_content_setting_values.notifications": 1,
            })
            service = ChromeService(ChromeDriverManager().install())
            self.driver = webdriver.Chrome(service=service, options=options)
            self.logger.log("YouTube", f"ChromeDriver started with profile: {CHROME_PROFILE_DIR}")
            return True
        except Exception as e:
            self.logger.log("YouTube", f"Selenium init failed: {e}")
            self.driver = None
            return False

    def open_home(self):
        if not self.ensure_driver():
            return False
        try:
            self.driver.get("https://www.youtube.com/")
            self.logger.log("YouTube", "Opened YouTube home")
            return True
        except Exception as e:
            self.logger.log("YouTube", f"Open home failed: {e}")
            return False

    def _exec_js(self, script):
        try:
            return self.driver.execute_script(script)
        except Exception as e:
            self.logger.log("YouTube", f"JS error: {e}")
            return None

    def _wait_for(self, cond_fn, timeout=12, interval=0.25):
        start = time.time()
        while time.time() - start < timeout:
            try:
                if cond_fn():
                    return True
            except Exception:
                pass
            time.sleep(interval)
        return False

    def _video_ready(self):
        return bool(self._exec_js('return document.querySelector("video") !== null;'))

    def play_query(self, query: str):
        if not self.ensure_driver():
            return False
        try:
            self.driver.get(f"https://www.youtube.com/results?search_query={query}")
            # Wait for results and click first video
            ok = self._wait_for(
                lambda: self._exec_js('return !!document.querySelector("a#video-title");'),
                timeout=10
            )
            if not ok:
                self.logger.log("YouTube", "No results found to click.")
                return False
            self._exec_js('const a=document.querySelector("a#video-title"); if(a){a.click();}')
            # Wait until <video> appears then ensure playing
            v_ok = self._wait_for(self._video_ready, timeout=10)
            if v_ok:
                # Ensure it plays (some regions pause by default)
                self._exec_js('var v=document.querySelector("video"); if(v){v.play();}')
                self.logger.log("YouTube", f"Playing: {query}")
                return True
            else:
                self.logger.log("YouTube", "Video element not ready after click.")
                return False
        except Exception as e:
            self.logger.log("YouTube", f"Search/play failed: {e}")
            return False

    # Playback controls
    def play(self):
        return self._exec_js('var v=document.querySelector("video"); if(v){v.play(); return true;} else { return false; }')

    def pause(self):
        return self._exec_js('var v=document.querySelector("video"); if(v){v.pause(); return true;} else { return false; }')

    def next(self):
        try:
            body = self.driver.find_element(By.TAG_NAME, "body")
            body.send_keys(Keys.SHIFT, "n")
            return True
        except Exception:
            return bool(self._exec_js('var b=document.querySelector(\'button[aria-label*="Next"]\'); if(b){b.click(); return true;} else {return false;}'))

    def previous(self):
        try:
            body = self.driver.find_element(By.TAG_NAME, "body")
            body.send_keys(Keys.SHIFT, "p")
            return True
        except Exception:
            return bool(self._exec_js('var b=document.querySelector(\'button[aria-label*="Previous"]\'); if(b){b.click(); return true;} else {return false;}'))

    def volume_up(self):
        return self._exec_js('var v=document.querySelector("video"); if(v){v.volume=Math.min(1,(v.volume+0.1)); return v.volume;} else {return null;}')

    def volume_down(self):
        return self._exec_js('var v=document.querySelector("video"); if(v){v.volume=Math.max(0,(v.volume-0.1)); return v.volume;} else {return null;}')

    def fullscreen(self):
        return self._exec_js('var v=document.querySelector("video"); if(v && v.requestFullscreen){v.requestFullscreen(); return true;} else {return false;}')

    def exit_fullscreen(self):
        return self._exec_js('if(document.fullscreenElement){document.exitFullscreen(); return true;} else {return false;}')

# -------------------------
# Command Router
# -------------------------
class CommandRouter:
    def __init__(self, logger: Logger, speaker: TTS, yt: YouTubeController):
        self.logger = logger
        self.speaker = speaker
        self.yt = yt

    def _normalize_play_intent(self, t: str) -> str:
        # Handles "play any tamil songs in youtube" -> "any tamil songs"
        # pattern: play <something> (on|in)? youtube
        m = re.match(r"^play\s+(.+?)\s+(?:on|in)\s+youtube$", t)
        if m:
            return m.group(1).strip()
        # Also allow "play <something>" (we'll still try on YouTube if asked later)
        return ""

    def execute(self, text: str) -> bool:
        t = text.lower().strip()

        # Interrupt
        if t in {"stop", "jarvis wait", "jarvis stop"}:
            self.speaker.stop()
            return True

        # Quit
        if t in {"exit", "quit", "shutdown jarvis", "turn off"}:
            self.speaker.speak("Goodbye! Shutting down now.")
            threading.Thread(target=lambda: (time.sleep(1.1), os._exit(0)), daemon=True).start()
            return True

        # Simple quick links / apps
        quick = {
            "open google": lambda: webbrowser.open("https://google.com"),
            "open notepad": lambda: os.system("notepad" if os.name == "nt" else "gedit"),
            "open calculator": lambda: os.system("calc" if os.name == "nt" else "gnome-calculator"),
        }
        for k, fn in quick.items():
            if k in t:
                fn()
                self.speaker.speak(f"Executing: {k}")
                return True

        # Open YouTube home
        if "open youtube" in t or "youtube open" in t:
            if self.yt.open_home():
                self.speaker.speak("Opening YouTube.")
            else:
                self.speaker.speak("Sorry, I couldn't open YouTube.")
            return True

        # Play on YouTube (robust)
        intent = self._normalize_play_intent(t)
        if intent:
            ok = self.yt.play_query(intent)
            if ok:
                self.speaker.speak(f"Playing {intent} on YouTube.")
            else:
                self.speaker.speak("Sorry, I couldn't play that on YouTube.")
            return True

        # Fallback explicit pattern (legacy)
        m = re.match(r"^play\s+(.+)$", t)
        if m and ("youtube" in t):
            song = m.group(1).replace("on youtube", "").replace("in youtube", "").strip()
            ok = self.yt.play_query(song)
            if ok:
                self.speaker.speak(f"Playing {song} on YouTube.")
            else:
                self.speaker.speak("Sorry, I couldn't play that on YouTube.")
            return True

        # Playback controls
        if t in {"pause", "pause video"}:
            ok = self.yt.pause()
            self.speaker.speak("Paused." if ok else "Couldn't pause.")
            return True
        if t in {"play", "play video"}:
            ok = self.yt.play()
            self.speaker.speak("Playing." if ok else "Couldn't play.")
            return True
        if t in {"next", "next video", "play next"}:
            ok = self.yt.next()
            self.speaker.speak("Next." if ok else "Couldn't go next.")
            return True
        if t in {"previous", "previous video", "play previous"}:
            ok = self.yt.previous()
            self.speaker.speak("Previous." if ok else "Couldn't go previous.")
            return True
        if t in {"volume up", "turn it up", "increase volume"}:
            v = self.yt.volume_up()
            self.speaker.speak("Volume increased." if v is not None else "Couldn't change volume.")
            return True
        if t in {"volume down", "turn it down", "decrease volume"}:
            v = self.yt.volume_down()
            self.speaker.speak("Volume decreased." if v is not None else "Couldn't change volume.")
            return True
        if t in {"fullscreen", "full screen"}:
            ok = self.yt.fullscreen()
            self.speaker.speak("Fullscreen." if ok else "Couldn't go fullscreen.")
            return True
        if t in {"exit fullscreen", "leave fullscreen"}:
            ok = self.yt.exit_fullscreen()
            self.speaker.speak("Exited fullscreen." if ok else "Couldn't exit fullscreen.")
            return True

        return False

# -------------------------
# Memory helpers (NLP)
# -------------------------
MEM_SET_PATTERNS = [
    r"^my\s+([\w\s']+?)\s+is\s+(.+)$",
    r"^remember\s+that\s+my\s+([\w\s']+?)\s+is\s+(.+)$",
]
MEM_GET_PATTERNS = [
    r"^what\s+is\s+my\s+([\w\s']+?)$",
]
MEM_FORGET_PATTERNS = [
    r"^forget\s+my\s+([\w\s']+?)$",
]

def try_handle_memory(text: str, speaker: TTS) -> bool:
    t = text.lower().strip()
    for p in MEM_SET_PATTERNS:
        m = re.match(p, t)
        if m:
            key, value = m.group(1).strip(), m.group(2).strip()
            memory.update(key, value)
            speaker.speak(f"Got it. I'll remember your {key} is {value}.")
            return True
    for p in MEM_GET_PATTERNS:
        m = re.match(p, t)
        if m:
            key = m.group(1).strip()
            val = memory.get(key)
            speaker.speak(f"You told me your {key} is {val}." if val else f"I don't know your {key} yet.")
            return True
    for p in MEM_FORGET_PATTERNS:
        m = re.match(p, t)
        if m:
            key = m.group(1).strip()
            ok = memory.forget(key)
            speaker.speak("Forgot that detail." if ok else "I didn't have that saved.")
            return True
    return False

# -------------------------
# Main App (Tkinter + threads)
# -------------------------
class JarvisApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Jarvis AI Control Panel — Improved (Female Voice + YouTube AutoPlay)")
        self.root.geometry("820x660")

        self.persona_var = tk.StringVar(value=DEFAULT_PERSONA)
        self.voice_mode = tk.BooleanVar(value=True)  # True=voice, False=chat
        self.listening = threading.Event()

        self._build_ui()

        self.logger = Logger(self.log_box)
        self.speaker = TTS(self.logger)
        self.listener = Listener(self.logger)
        self.chat = Chat(self.logger)
        self.router = CommandRouter(self.logger, self.speaker, YouTubeController(self.logger))

    def _build_ui(self):
        top = ttk.Frame(self.root)
        top.pack(fill=tk.X, padx=12, pady=10)

        ttk.Label(top, text="Persona:").pack(side=tk.LEFT)
        persona_cb = ttk.Combobox(top, textvariable=self.persona_var, values=list(personalities.keys()), state="readonly", width=14)
        persona_cb.pack(side=tk.LEFT, padx=8)

        self.mode_btn = ttk.Button(top, text="Switch to Chat Mode", command=self.toggle_mode)
        self.mode_btn.pack(side=tk.LEFT, padx=8)

        self.listen_btn = ttk.Button(top, text="Start Listening", command=self.toggle_listen)
        self.listen_btn.pack(side=tk.LEFT, padx=8)

        self.wake_chk_var = tk.BooleanVar(value=USE_WAKE_WORD)
        self.wake_chk = ttk.Checkbutton(top, text=f"Use wake word '{WAKE_WORD}'", variable=self.wake_chk_var)
        self.wake_chk.pack(side=tk.LEFT, padx=8)

        self.log_box = tk.Text(self.root, height=26, wrap=tk.WORD)
        self.log_box.pack(fill=tk.BOTH, expand=True, padx=12, pady=8)

        bottom = ttk.Frame(self.root)
        bottom.pack(fill=tk.X, padx=12, pady=6)

        self.entry = ttk.Entry(bottom)
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.entry.bind("<Return>", self.on_send)

        ttk.Button(bottom, text="Send", command=self.on_send).pack(side=tk.LEFT, padx=8)

    def toggle_mode(self):
        if self.voice_mode.get():
            self.voice_mode.set(False)
            self.mode_btn.config(text="Switch to Voice Mode")
            self.speaker.speak("Chat mode enabled.")
        else:
            self.voice_mode.set(True)
            self.mode_btn.config(text="Switch to Chat Mode")
            self.speaker.speak("Voice mode enabled.")

    def toggle_listen(self):
        if self.listening.is_set():
            self.listening.clear()
            self.listen_btn.config(text="Start Listening")
            self.speaker.speak("Stopped listening.")
        else:
            self.listening.set()
            self.listen_btn.config(text="Stop Listening")
            self.speaker.speak("Listening started.")
            threading.Thread(target=self._voice_loop, daemon=True).start()

    def on_send(self, event=None):
        text = self.entry.get().strip()
        if not text:
            return
        self.entry.delete(0, tk.END)
        self.logger.log("You", text)
        self._handle_text(text)

    def _voice_loop(self):
        while self.listening.is_set() and self.voice_mode.get():
            spoken = self.listener.listen_once()
            if not spoken:
                continue
            self.logger.log("Debug", f"You said: {spoken}")
            if self.wake_chk_var.get():
                if not spoken.lower().startswith(WAKE_WORD.lower()):
                    continue
                spoken = spoken[len(WAKE_WORD):].strip(", .!?:; ").strip()
                if not spoken:
                    continue
            if spoken.lower().strip() in {"stop", "jarvis wait", "jarvis stop"}:
                self.speaker.stop()
                continue
            self._handle_text(spoken)

    def _handle_text(self, text: str):
        if try_handle_memory(text, self.speaker):
            return

        # Persona change
        if any(trigger in text.lower() for trigger in ["change personality", "be my", "act like"]):
            self.speaker.speak("Sure. Who should I be? You can say: friend, girlfriend, mom, dad, or AI.")
            choice = None
            if self.voice_mode.get():
                choice = self.listener.listen_once()
            else:
                import tkinter.simpledialog as sd
                choice = sd.askstring("Persona", "Enter persona (friend/girlfriend/mom/dad/ai):")
            if choice:
                self._switch_persona(choice)
            return

        # Router commands
        if self.router.execute(text):
            return

        # Chat fallback
        reply = self.chat.ask(text, self.persona_var.get())
        self.speaker.speak(reply)

    def _switch_persona(self, new_mode: str):
        nm = (new_mode or "").lower().strip()
        if nm in personalities:
            self.persona_var.set(nm)
            self.speaker.speak(f"Okay, I'll talk like your {nm} now.")
        else:
            self.speaker.speak("I couldn't recognize that personality.")

    def run(self):
        self.speaker.speak("Jarvis is ready.")
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.mainloop()

    def on_close(self):
        if messagebox.askokcancel("Quit", "Do you want to quit?"):
            try:
                self.listening.clear()
                self.speaker.stop()
            finally:
                self.root.destroy()
                os._exit(0)

# -------------------------
# Entry
# -------------------------
if __name__ == "__main__":
    app = JarvisApp()
    app.run()
