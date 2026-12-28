import os, sys, re, queue, shutil, subprocess, tempfile, threading, urllib.request
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

HERE = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))
DATA = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "A Whisper"
MODELS = DATA / "models"
LAST = DATA / "last_model.txt"
URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/"
CATALOG = {
    "v3 turbo q5 (574 MB, recommended)": "large-v3-turbo-q5_0",
    "v3 turbo q8 (874 MB)": "large-v3-turbo-q8_0",
    "v3 turbo full (1.6 GB)": "large-v3-turbo",
    "v3 q5 (1.1 GB, can translate)": "large-v3-q5_0",
    "v3 full (3.1 GB)": "large-v3",
    "v2 q5 (1.1 GB)": "large-v2-q5_0",
    "v2 full (3.1 GB)": "large-v2",
    "small q8 (264 MB, fastest)": "small-q8_0",
}
LANGS = {"Auto detect": "auto", "English": "en", "Indonesian": "id", "Javanese": "jw",
         "Sundanese": "su", "Malay": "ms", "Japanese": "ja", "Korean": "ko",
         "Chinese": "zh", "Arabic": "ar", "Hindi": "hi", "Thai": "th",
         "Vietnamese": "vi", "Spanish": "es", "French": "fr", "German": "de",
         "Italian": "it", "Portuguese": "pt", "Russian": "ru", "Dutch": "nl",
         "Turkish": "tr", "Tagalog": "tl"}


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("A Whisper")
        self.minsize(640, 560)
        self.q, self.proc, self.stopped = queue.Queue(), None, False
        saved = LAST.read_text("utf-8") if LAST.exists() else ""
        self.model = tk.StringVar(value=saved if Path(saved).is_file() else "")
        self.media, self.out = tk.StringVar(), tk.StringVar()
        self.pick = tk.StringVar(value=next(iter(CATALOG)))
        self.lang = tk.StringVar(value="Auto detect")
        self.translate = tk.BooleanVar()
        self.gpu = tk.BooleanVar(value=True)
        self.fast = tk.BooleanVar(value=True)
        self.buttons = []

        f = ttk.Frame(self, padding=18)
        f.pack(fill="both", expand=True)
        f.columnconfigure(1, weight=1)

        def button(text, cmd, row):
            b = ttk.Button(f, text=text, command=cmd)
            b.grid(row=row, column=2, sticky="ew", padx=(8, 0), pady=4)
            self.buttons.append(b)

        def row(r, label, widget):
            ttk.Label(f, text=label).grid(row=r, column=0, sticky="w", padx=(0, 12))
            widget.grid(row=r, column=1, sticky="ew", pady=4)

        def path_box(var):
            return ttk.Entry(f, textvariable=var, state="readonly")

        row(0, "Get a model", ttk.Combobox(f, textvariable=self.pick, values=list(CATALOG), state="readonly"))
        button("Download", self.download, 0)
        row(1, "Model (.bin)", path_box(self.model))
        button("Browse…", self.pick_model, 1)
        row(2, "Audio or video", path_box(self.media))
        button("Browse…", self.pick_media, 2)
        row(3, "Spoken language", ttk.Combobox(f, textvariable=self.lang, values=list(LANGS)))
        row(4, "Save as", path_box(self.out))
        button("Save as…", self.pick_out, 4)

        opts = ttk.Frame(f)
        opts.grid(row=5, column=0, columnspan=3, sticky="w", pady=8)
        for text, var in (("Translate to English", self.translate),
                          ("Use Intel GPU", self.gpu), ("Fast mode", self.fast)):
            ttk.Checkbutton(opts, text=text, variable=var).pack(side="left", padx=(0, 16))

        bar = ttk.Frame(f)
        bar.grid(row=6, column=0, columnspan=3, sticky="ew")
        go = ttk.Button(bar, text="Transcribe", command=self.transcribe)
        go.pack(side="left")
        self.buttons.append(go)
        ttk.Button(bar, text="Stop", command=self.stop).pack(side="left", padx=8)
        self.progress = ttk.Progressbar(bar, maximum=100)
        self.progress.pack(side="left", fill="x", expand=True)

        self.log = tk.Text(f, height=12, wrap="word", font=("Consolas", 9), state="disabled")
        self.log.grid(row=7, column=0, columnspan=3, sticky="nsew", pady=(10, 0))
        f.rowconfigure(7, weight=1)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.after(100, self.poll)

    def set_model(self, path):
        self.model.set(path)
        DATA.mkdir(parents=True, exist_ok=True)
        LAST.write_text(path, "utf-8")

    def pick_model(self):
        p = filedialog.askopenfilename(filetypes=[("Whisper model", "*.bin")])
        if p:
            self.set_model(p)

    def pick_media(self):
        p = filedialog.askopenfilename(filetypes=[("All files", "*.*")])
        if p:
            self.media.set(p)
            self.out.set("")

    def pick_out(self):
        stem = Path(self.media.get()).stem if self.media.get() else "output"
        p = filedialog.asksaveasfilename(
            initialfile=stem, defaultextension=".srt",
            filetypes=[("SRT subtitles", "*.srt"), ("Text", "*.txt")])
        if p:
            self.out.set(p)

    def start(self, job):
        self.stopped = False
        self.progress["value"] = 0
        for b in self.buttons:
            b["state"] = "disabled"

        def work():
            try:
                job()
            except Exception as e:
                self.q.put(("log", "Stopped.\n" if self.stopped else f"Error: {e}\n"))
            finally:
                self.q.put(("done", None))

        threading.Thread(target=work, daemon=True).start()

    def download(self):
        name = f"ggml-{CATALOG[self.pick.get()]}.bin"
        dest = MODELS / name
        if dest.exists():
            return self.set_model(str(dest))

        def job():
            MODELS.mkdir(parents=True, exist_ok=True)
            part = dest.with_suffix(".part")
            self.q.put(("log", f"Downloading {name}…\n"))
            with urllib.request.urlopen(URL + name, timeout=60) as r, open(part, "wb") as out:
                total, got = int(r.headers.get("Content-Length", 0)), 0
                while chunk := r.read(1 << 20):
                    if self.stopped:
                        raise RuntimeError("stopped")
                    out.write(chunk)
                    got += len(chunk)
                    if total:
                        self.q.put(("pct", got * 100 / total))
            if total and got != total:
                raise RuntimeError("Download incomplete. Press Download again.")
            part.replace(dest)
            self.q.put(("model", str(dest)))
            self.q.put(("log", "Model ready.\n"))

        self.start(job)

    def run(self, cmd, cwd):
        if self.stopped:
            raise RuntimeError("stopped")
        self.proc = subprocess.Popen(
            cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for line in self.proc.stdout:
            self.q.put(("log", line))
            if m := re.search(r"progress\s*=\s*(\d+)%", line):
                self.q.put(("pct", int(m[1])))
        if self.proc.wait():
            raise RuntimeError(f"{Path(cmd[0]).name} failed. See the messages above.")

    def transcribe(self):
        model, media = self.model.get(), self.media.get()
        if not model or not media:
            return messagebox.showinfo("A Whisper", "Choose a model and an audio or video file first.")
        if not self.out.get():
            self.pick_out()
        dest = self.out.get()
        if not dest:
            return
        translate = self.translate.get()
        if translate and "turbo" in Path(model).name and not messagebox.askyesno(
                "A Whisper", "Turbo models translate poorly or not at all. Use v3 or v2 instead.\n\nContinue anyway?"):
            return
        kind = "txt" if dest.lower().endswith(".txt") else "srt"
        lang = LANGS.get(self.lang.get(), self.lang.get().strip().lower())
        args = ["-m", model, "-f", "in.wav", "-of", "out", f"-o{kind}", "-l", lang,
                "-t", str(min(4, os.cpu_count() or 4)), "-pp"]
        if translate:
            args.append("-tr")
        if not self.gpu.get():
            args.append("-ng")
        if self.fast.get():
            args += ["-bs", "1", "-bo", "1"]

        def job():
            with tempfile.TemporaryDirectory() as tmp:
                self.q.put(("log", "Converting to WAV…\n"))
                self.run([str(HERE / "ffmpeg.exe"), "-y", "-hide_banner", "-loglevel", "error",
                          "-i", media, "-vn", "-ar", "16000", "-ac", "1",
                          "-c:a", "pcm_s16le", "in.wav"], tmp)
                self.q.put(("log", "Transcribing…\n"))
                self.run([str(HERE / "whisper-cli.exe"), *args], tmp)
                result = Path(tmp) / f"out.{kind}"
                if not result.exists():
                    raise RuntimeError("No output was produced. See the messages above.")
                shutil.move(result, dest)
                self.q.put(("pct", 100))
                self.q.put(("log", f"\nSaved: {dest}\n"))

        self.start(job)

    def stop(self):
        self.stopped = True
        if self.proc and self.proc.poll() is None:
            self.proc.kill()

    def close(self):
        self.stop()
        self.destroy()

    def poll(self):
        while not self.q.empty():
            kind, value = self.q.get()
            if kind == "log":
                self.log["state"] = "normal"
                self.log.insert("end", value)
                self.log.see("end")
                self.log["state"] = "disabled"
            elif kind == "pct":
                self.progress["value"] = value
            elif kind == "model":
                self.set_model(value)
            else:
                for b in self.buttons:
                    b["state"] = "normal"
        self.after(100, self.poll)


if __name__ == "__main__":
    App().mainloop()
