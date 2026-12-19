import argparse
import hashlib
import json
import os
from pathlib import Path


def clean_str(value: object, limit: int) -> str:
    return str(value or "").replace("<", "").replace(">", "").strip()[:limit].strip()


def load_metadata(path: Path) -> dict:
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise ValueError("YouTube metadata must be a JSON object.")
    title = clean_str(metadata.get("youtube_title"), 100)
    description = clean_str(metadata.get("youtube_description", ""), 4900)
    raw_tags = metadata.get("youtube_tags", [])
    if not title:
        raise ValueError("YouTube metadata must include a non-empty youtube_title.")
    if not isinstance(raw_tags, list):
        raise ValueError("youtube_tags must be a list of strings.")
    tags, seen, total = [], set(), 0
    for item in raw_tags:
        tag = clean_str(item, 40)
        if not tag or tag.casefold() in seen:
            continue
        cost = len(tag) + (1 if tags else 0)
        if total + cost > 480:
            break
        tags.append(tag)
        seen.add(tag.casefold())
        total += cost
    return {"title": title, "description": description, "tags": tags}


def make_video_body(metadata: dict, privacy_status: str = "public", language: str = "en") -> dict:
    if privacy_status not in {"public", "private", "unlisted"}:
        raise ValueError("privacy_status must be public, private, or unlisted.")
    return {
        "snippet": {
            **metadata,
            "categoryId": "27",  # Education
            "defaultLanguage": language,
            "defaultAudioLanguage": language,
        },
        "status": {"privacyStatus": privacy_status, "selfDeclaredMadeForKids": False},
    }


def credentials_from_environment():
    required = ("YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET", "YOUTUBE_REFRESH_TOKEN")
    missing = [name for name in required if not os.environ.get(name, "").strip()]
    if missing:
        raise RuntimeError(f"Missing required YouTube secrets: {', '.join(missing)}")
    from google.oauth2.credentials import Credentials
    return Credentials(
        token=None,
        refresh_token=os.environ["YOUTUBE_REFRESH_TOKEN"].strip(),
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["YOUTUBE_CLIENT_ID"].strip(),
        client_secret=os.environ["YOUTUBE_CLIENT_SECRET"].strip(),
    )


def check_auth() -> None:
    from google.auth.exceptions import RefreshError
    from google.auth.transport.requests import Request
    credentials = credentials_from_environment()
    try:
        credentials.refresh(Request())
    except RefreshError as exc:
        raise RuntimeError(
            "YouTube authorization failed. Run python get_refresh_token.py with the matching OAuth client, "
            "then replace YOUTUBE_REFRESH_TOKEN in GitHub Actions secrets. The token must include youtube.force-ssl "
            "to attach native captions."
        ) from exc
    print("YouTube OAuth refresh succeeded.")


def _receipt_path(video_path: Path) -> tuple[Path, str]:
    digest = hashlib.sha256()
    with video_path.open("rb") as video_file:
        for chunk in iter(lambda: video_file.read(1024 * 1024), b""):
            digest.update(chunk)
    video_hash = digest.hexdigest()
    return video_path.with_name(f"sha256-{video_hash}.upload.json"), video_hash


def attach_captions(youtube, video_id: str, srt_path: Path, language: str) -> bool:
    from googleapiclient.errors import HttpError
    from googleapiclient.http import MediaFileUpload
    if not srt_path.is_file():
        print(f"[YouTube] No subtitle file found at {srt_path}; burned-in captions remain available.")
        return False
    try:
        youtube.captions().insert(
            part="snippet",
            body={"snippet": {
                "videoId": video_id, "language": language,
                "name": "English" if language == "en" else language, "isDraft": False,
            }},
            media_body=MediaFileUpload(str(srt_path), mimetype="application/octet-stream"),
        ).execute()
    except HttpError as exc:
        print(
            f"[YouTube] Native captions skipped ({exc.resp.status}). Reauthorize with "
            "https://www.googleapis.com/auth/youtube.force-ssl; the video remains public.",
            flush=True,
        )
        return False
    print(f"[YouTube] Attached native captions: {srt_path.name}", flush=True)
    return True


def upload_video(
    video_path: Path,
    metadata_path: Path = Path("video_meta.json"),
    receipt_path: Path | None = None,
    *,
    privacy_status: str = "public",
) -> str:
    if not video_path.is_file():
        raise FileNotFoundError(f"Rendered video not found: {video_path}")
    default_receipt, video_hash = _receipt_path(video_path)
    output_path = receipt_path or default_receipt
    if output_path.exists():
        raise RuntimeError(f"Upload receipt already exists for {video_path}; inspect it before retrying.")
    raw_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata = load_metadata(metadata_path)
    language = raw_metadata.get("language", "en")

    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload
    youtube = build("youtube", "v3", credentials=credentials_from_environment(), cache_discovery=False)
    request = youtube.videos().insert(
        part="snippet,status",
        body=make_video_body(metadata, privacy_status=privacy_status, language=language),
        media_body=MediaFileUpload(str(video_path), mimetype="video/mp4", chunksize=8 * 1024 * 1024, resumable=True),
    )
    print(f"[YouTube] Uploading '{metadata['title']}' as {privacy_status}...", flush=True)
    response = None
    while response is None:
        status, response = request.next_chunk(num_retries=5)
        if status:
            print(f"[YouTube] Upload progress: {status.progress() * 100:.0f}%", flush=True)
    video_id = response.get("id")
    if not video_id:
        raise RuntimeError("YouTube returned no video ID; inspect the channel before retrying.")
    url = f"https://www.youtube.com/watch?v={video_id}"
    actual_privacy = response.get("status", {}).get("privacyStatus")
    receipt = {"video_id": video_id, "url": url, "privacy_status": actual_privacy, "video_sha256": video_hash}
    output_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    if actual_privacy != privacy_status:
        raise RuntimeError(
            f"YouTube returned privacy status {actual_privacy!r} instead of {privacy_status!r} for {video_id}. "
            "Inspect the existing video; do not create a duplicate upload."
        )
    if raw_metadata.get("srt_file"):
        attach_captions(youtube, video_id, Path(raw_metadata["srt_file"]), language)
    print(f"[YouTube] Published {privacy_status}: {url}", flush=True)
    return video_id


def publish_video(video_id: str) -> str:
    if not video_id.strip():
        raise ValueError("A YouTube video ID is required.")
    from googleapiclient.discovery import build
    youtube = build("youtube", "v3", credentials=credentials_from_environment(), cache_discovery=False)
    response = youtube.videos().update(
        part="status", body={"id": video_id, "status": {"privacyStatus": "public"}},
    ).execute()
    if response.get("status", {}).get("privacyStatus") != "public":
        raise RuntimeError(f"YouTube did not confirm public visibility for {video_id}.")
    print(f"[YouTube] Set existing video to public: https://www.youtube.com/watch?v={video_id}")
    return video_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload a 3D explainer Short and its timed captions to YouTube.")
    parser.add_argument("--video", type=Path, default=None, help="Defaults to video_file in video_meta.json")
    parser.add_argument("--metadata", type=Path, default=Path("video_meta.json"))
    parser.add_argument("--privacy", choices=["public", "private", "unlisted"], default=os.getenv("YOUTUBE_PRIVACY_STATUS", "public"))
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--check-auth", action="store_true")
    operation.add_argument("--publish-video-id", help="Make an existing upload public without uploading again")
    args = parser.parse_args()
    if args.check_auth:
        check_auth()
    elif args.publish_video_id:
        publish_video(args.publish_video_id)
    else:
        raw_metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
        video = args.video or Path(raw_metadata.get("video_file", f"final_{raw_metadata.get('topic_id', 'explainer')}.mp4"))
        upload_video(video, args.metadata, privacy_status=args.privacy)


if __name__ == "__main__":
    main()