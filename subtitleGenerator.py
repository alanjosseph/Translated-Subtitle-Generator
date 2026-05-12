import argparse
import os
from pathlib import Path

import torch
import whisper
from moviepy import VideoFileClip


def extract_audio(video_path: str, audio_path: str) -> None:
    """
    Extract audio from a video file and save it as a WAV file.

    Args:
        video_path: Path to the input video file.
        audio_path: Path where the extracted audio will be saved.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    clip = VideoFileClip(video_path)

    if clip.audio is None:
        clip.close()
        raise ValueError("The provided video file does not contain an audio track.")

    clip.audio.write_audiofile(audio_path, codec="pcm_s16le")
    clip.close()


def seconds_to_srt_time(seconds: float) -> str:
    """
    Convert seconds to SRT timestamp format: HH:MM:SS,mmm.

    Args:
        seconds: Time in seconds.

    Returns:
        Formatted SRT timestamp.
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    milliseconds = int(round((seconds - int(seconds)) * 1000))

    return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"


def create_srt_from_segments(segments: list, srt_path: str) -> None:
    """
    Create an SRT subtitle file from Whisper transcription segments.

    Args:
        segments: Whisper output segments.
        srt_path: Output SRT file path.
    """
    with open(srt_path, "w", encoding="utf-8") as file:
        for index, segment in enumerate(segments, start=1):
            start_time = seconds_to_srt_time(segment["start"])
            end_time = seconds_to_srt_time(segment["end"])
            text = segment["text"].strip()

            file.write(f"{index}\n")
            file.write(f"{start_time} --> {end_time}\n")
            file.write(f"{text}\n\n")


def translate_video_to_english_subtitles(
    video_path: str,
    audio_path: str,
    srt_path: str,
    model_size: str = "small",
    source_language: str = "hi",
    cleanup_audio: bool = True,
) -> None:
    """
    Generate English subtitles from a video file using Whisper translation.

    Args:
        video_path: Path to the input video file.
        audio_path: Path to save the temporary extracted audio.
        srt_path: Path to save the generated SRT subtitle file.
        model_size: Whisper model size.
        source_language: Source language code. Hindi is 'hi'.
        cleanup_audio: Whether to delete temporary audio after processing.
    """
    print("Extracting audio...")
    extract_audio(video_path, audio_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading Whisper model '{model_size}' on {device}...")

    model = whisper.load_model(model_size).to(device)

    print("Translating audio to English subtitles...")
    result = model.transcribe(
        audio_path,
        task="translate",
        language=source_language,
    )

    print("Creating SRT file...")
    create_srt_from_segments(result["segments"], srt_path)

    if cleanup_audio and os.path.exists(audio_path):
        os.remove(audio_path)

    print(f"Subtitles created successfully: {srt_path}")


def parse_arguments() -> argparse.Namespace:
    """
    Parse command-line arguments.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Generate English subtitles from a Hindi video using Whisper."
    )

    parser.add_argument(
        "--video",
        required=True,
        help="Path to the input video file.",
    )

    parser.add_argument(
        "--output",
        default="english_subtitles.srt",
        help="Path to the output SRT subtitle file.",
    )

    parser.add_argument(
        "--audio",
        default="temp_audio.wav",
        help="Path for temporary extracted audio file.",
    )

    parser.add_argument(
        "--model",
        default="small",
        choices=["tiny", "base", "small", "medium", "large"],
        help="Whisper model size.",
    )

    parser.add_argument(
        "--language",
        default="hi",
        help="Source language code. Default is 'hi' for Hindi.",
    )

    parser.add_argument(
        "--keep-audio",
        action="store_true",
        help="Keep the extracted temporary audio file.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()

    video_file = Path(args.video)
    output_file = Path(args.output)
    audio_file = Path(args.audio)

    translate_video_to_english_subtitles(
        video_path=str(video_file),
        audio_path=str(audio_file),
        srt_path=str(output_file),
        model_size=args.model,
        source_language=args.language,
        cleanup_audio=not args.keep_audio,
    )