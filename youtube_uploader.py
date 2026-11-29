import argparse
import json
import os
from pathlib import Path

YOUTUBE_UPLOAD_SCOPE = "https://www.googleapis.com/auth/youtube.upload"


def load_metadata(path: Path) -> dict:
    with path.open(encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)

    if not isinstance(metadata, dict):
        raise ValueError("YouTube metadata must be a JSON object.")

    title = metadata.get("youtube_title")
    description = metadata.get("youtube_description", "")
    tags = metadata.get("youtube_tags", [])

    if not isinstance(title, str) or not title.strip():
        raise ValueError("YouTube metadata must include a non-empty youtube_title.")
    if len(title) > 100:
        raise ValueError("YouTube title must be 100 characters or fewer.")
    if not isinstance(description, str):
        raise ValueError("youtube_description must be a string.")
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        raise ValueError("youtube_tags must be a list of strings.")

    return {
        "title": title.strip(),
        "description": description,
        "tags": tags,
    }


def make_video_body(metadata: dict) -> dict:
    return {
        "snippet": metadata,
        "status": {"privacyStatus": "private"},
    }


def credentials_from_environment():
    required = ("YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET", "YOUTUBE_REFRESH_TOKEN")
    missing = [name for name in required if not os.environ.get(name, "").strip()]
    if missing:
        raise RuntimeError(f"Missing required YouTube secrets: {', '.join(missing)}")

    from google.oauth2.credentials import Credentials

    return Credentials(
        token=None,
        refresh_token=os.environ["YOUTUBE_REFRESH_TOKEN"],
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["YOUTUBE_CLIENT_ID"],
        client_secret=os.environ["YOUTUBE_CLIENT_SECRET"],
        scopes=[YOUTUBE_UPLOAD_SCOPE],
    )


def upload_video(video_path: Path, metadata_path: Path) -> str:
    if not video_path.is_file():
        raise FileNotFoundError(f"Rendered video not found: {video_path}")

    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    credentials = credentials_from_environment()
    youtube = build("youtube", "v3", credentials=credentials, cache_discovery=False)
    request = youtube.videos().insert(
        part="snippet,status",
        body=make_video_body(load_metadata(metadata_path)),
        media_body=MediaFileUpload(
            str(video_path),
            mimetype="video/mp4",
            chunksize=8 * 1024 * 1024,
            resumable=True,
        ),
    )

    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            print(f"YouTube upload progress: {status.progress() * 100:.0f}%")

    video_id = response.get("id")
    if not video_id:
        raise RuntimeError("YouTube upload completed without returning a video ID.")
    print(f"Uploaded private YouTube video: https://www.youtube.com/watch?v={video_id}")
    return video_id


def main():
    parser = argparse.ArgumentParser(description="Upload the generated video to YouTube privately.")
    parser.add_argument("--video", type=Path, default=Path("final_hindi_short.mp4"))
    parser.add_argument("--metadata", type=Path, default=Path("video_meta.json"))
    args = parser.parse_args()
    upload_video(args.video, args.metadata)


if __name__ == "__main__":
    main()
