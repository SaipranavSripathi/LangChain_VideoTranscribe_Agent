from pathlib import Path
import whisper
import subprocess
import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# ---------------- Groq setup ----------------
GROQ_API_KEY = "GROQ API KEY"
llm = ChatGroq(model="llama-3.1-8b-instant", api_key=GROQ_API_KEY, temperature=0)

# ---------------- PDF -> TXT ----------------
def pdf_to_txt(pdf_path: Path, txt_path: Path) -> None:
    """
    Convert a PDF to TXT using the `pdftotext` CLI from Poppler.
    Requires: brew install poppler
    """
    print(f"📄 Converting PDF to TXT: {pdf_path.name} -> {txt_path.name}")
    # -layout keeps approximate formatting; you can drop it if not needed
    subprocess.run(
        ["pdftotext", "-layout", str(pdf_path), str(txt_path)],
        check=True,
    )
    print(f"✅ PDF converted to: {txt_path}")

# ---------------- Helpers ----------------
def read_text_file(file_path: str) -> str:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Text file not found: {file_path}")
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1")

def build_analysis_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_template("""
You are an expert academic reviewer. Given a VIDEO TRANSCRIPT and a RESEARCH PAPER,
evaluate how well the video explains the paper.

VIDEO TRANSCRIPT:
{transcript}

RESEARCH PAPER:
{paper_content}

Write your answer in this structure:

1. Overall score (1–10) with one-line justification.
2. Strengths of the video explanation.
3. Weaknesses / missing concepts relative to the paper.
4. Concrete suggestions to improve the video.
5. Brief mapping of which key sections/concepts of the paper are:
   - well covered
   - partially covered
   - missing.

Be concise but specific and technical where useful.
""")

def analyze_video_vs_paper(transcript: str, paper_content: str) -> str:
    prompt = build_analysis_prompt()
    chain = prompt | llm
    resp = chain.invoke({
        "transcript": transcript,
        "paper_content": paper_content[:4000],
    })
    return resp.content

# ---------------- Main pipeline ----------------
def transcribe_and_analyze(
    input_folder: str = "./videos",
    transcripts_folder: str = "./transcripts",
    results_folder: str = "./results",
    paper_pdf_path: str = "./paper.pdf",
):
    input_path = Path(input_folder)
    transcripts_path = Path(transcripts_folder)
    results_path = Path(results_folder)

    transcripts_path.mkdir(exist_ok=True)
    results_path.mkdir(exist_ok=True)

    if not list(input_path.iterdir()):
        print("❌ No videos found in ./videos folder.")
        return

    # ----- Handle paper: PDF -> TXT in same location -----
    pdf_path = Path(paper_pdf_path)
    if not pdf_path.exists():
        print(f"❌ Paper PDF not found: {pdf_path}")
        paper_content = None
    else:
        txt_path = pdf_path.with_suffix(".txt")  # same location, same base name
        if not txt_path.exists():
            try:
                pdf_to_txt(pdf_path, txt_path)
            except Exception as e:
                print(f"❌ Failed to convert PDF to TXT: {e}")
                paper_content = None
            else:
                paper_content = read_text_file(str(txt_path))
        else:
            print(f"📄 TXT already exists: {txt_path.name}")
            paper_content = read_text_file(str(txt_path))

    print("🚀 Loading Whisper model...")
    model = whisper.load_model("base")
    video_exts = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

    for video_file in input_path.iterdir():
        if video_file.suffix.lower() not in video_exts:
            continue

        print(f"\n🔄 Processing {video_file.name}...")
        try:
            # 1) Extract audio with ffmpeg
            audio_path = video_file.with_suffix(".wav")
            subprocess.run(
                ["ffmpeg", "-i", str(video_file), str(audio_path), "-y", "-loglevel", "quiet"],
                check=True,
            )

            # 2) Transcribe
            result = model.transcribe(str(audio_path))
            transcript = result["text"]

            # 3) Save transcript in transcripts/
            transcript_file = transcripts_path / f"{video_file.stem}_transcript.txt"
            transcript_file.write_text(transcript, encoding="utf-8")
            print(f"✅ Transcript saved: {transcript_file}")

            # 4) If paper loaded, run Groq analysis and save to results/
            if paper_content:
                print("📊 Running Groq analysis (video vs paper)...")
                analysis = analyze_video_vs_paper(transcript, paper_content)

                analysis_file = results_path / f"{video_file.stem}_analysis.txt"
                analysis_file.write_text(analysis, encoding="utf-8")
                print(f"✅ Analysis saved: {analysis_file}")

            # 5) Cleanup audio
            os.remove(audio_path)

        except Exception as e:
            print(f"❌ Error on {video_file.name}: {e}")

    print("\n🎉 Done!")

if __name__ == "__main__":
    # Place paper.pdf next to app.py
    transcribe_and_analyze(
        input_folder="./videos",
        transcripts_folder="./transcripts",
        results_folder="./results",
        paper_pdf_path="./research_paper.pdf",
    )
