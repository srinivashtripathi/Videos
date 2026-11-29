import argparse
import hashlib
import json
import os
import time
import urllib.parse
import uuid
from pathlib import Path

import requests


DEFAULT_GRAPH_API_VERSION = "v27.0"
GRAPH_API_BASE = "https://graph.instagram.com"
CLOUDINARY_API_BASE = "https://api.cloudinary.com/v1_1"


def instagram_graph_api_version() -> str:
    api_version = os.environ.get(
        "INSTAGRAM_GRAPH_API_VERSION", DEFAULT_GRAPH_API_VERSION
    ).strip()
    if not api_version.startswith("v") or not api_version[1:].replace(".", "").isdigit():
        raise ValueError("INSTAGRAM_GRAPH_API_VERSION must look like v27.0.")
    return api_version


def fetch_instagram_account(access_token: str, graph_api_version: str) -> dict:
    response = requests.get(
        f"{GRAPH_API_BASE}/{graph_api_version}/me",
        headers={"Authorization": f"Bearer {access_token}"},
        params={"fields": "user_id,username"},
        timeout=(15, 60),
    )
    response.raise_for_status()
    account = response.json()
    account_id = account.get("user_id") or account.get("id")
    if not isinstance(account_id, (str, int)) or not str(account_id):
        raise ValueError("Instagram /me response did not contain a professional account ID.")
    return {"id": str(account_id), "username": account.get("username", "")}


def _required_environment(names: tuple[str, ...]) -> dict[str, str]:
    values = {name: os.environ.get(name, "").strip() for name in names}
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise RuntimeError(f"Missing Instagram publishing configuration: {', '.join(missing)}")
    return values


def cloudinary_credentials_from_environment() -> tuple[str, str, str]:
    cloudinary_url = os.environ.get("CLOUDINARY_URL", "").strip()
    if cloudinary_url:
        parsed = urllib.parse.urlsplit(cloudinary_url)
        if (
            parsed.scheme != "cloudinary"
            or not parsed.hostname
            or not parsed.username
            or not parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                "CLOUDINARY_URL must use cloudinary://<api_key>:<api_secret>@<cloud_name> format."
            )
        return (
            parsed.hostname,
            urllib.parse.unquote(parsed.username),
            urllib.parse.unquote(parsed.password),
        )

    values = _required_environment(
        ("CLOUDINARY_CLOUD_NAME", "CLOUDINARY_API_KEY", "CLOUDINARY_API_SECRET")
    )
    return (
        values["CLOUDINARY_CLOUD_NAME"],
        values["CLOUDINARY_API_KEY"],
        values["CLOUDINARY_API_SECRET"],
    )


def cloudinary_signature(parameters: dict[str, str], api_secret: str) -> str:
    canonical = "&".join(
        f"{key}={value}" for key, value in sorted(parameters.items()) if value is not None
    )
    return hashlib.sha1(f"{canonical}{api_secret}".encode("utf-8")).hexdigest()


def load_instagram_caption(metadata_path: Path, fallback_caption: str = "") -> str:
    if not metadata_path.is_file():
        if fallback_caption.strip():
            return fallback_caption.strip()[:2200]
        raise FileNotFoundError(f"Video metadata not found: {metadata_path}")

    with metadata_path.open(encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)
    if not isinstance(metadata, dict):
        raise ValueError("Video metadata must be a JSON object.")

    title = metadata.get("youtube_title")
    description = metadata.get("youtube_description", "")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("Video metadata must include a non-empty youtube_title.")
    if not isinstance(description, str):
        raise ValueError("youtube_description must be a string.")

    caption = f"{title.strip()}\n\n{description.strip()}".strip()
    if len(caption) > 2200:
        caption = caption[:2197].rstrip() + "..."
    return caption


class CloudinaryTemporaryVideo:
    """Temporarily host a rendered video so Instagram can fetch it by HTTPS URL."""

    def __init__(self, cloud_name: str, api_key: str, api_secret: str):
        self.cloud_name = cloud_name
        self.api_key = api_key
        self.api_secret = api_secret

    def _signed_fields(self, parameters: dict[str, str]) -> dict[str, str]:
        fields = dict(parameters)
        fields["api_key"] = self.api_key
        fields["signature"] = cloudinary_signature(parameters, self.api_secret)
        return fields

    def upload(self, video_path: Path, public_id: str) -> str:
        timestamp = str(int(time.time()))
        parameters = {
            "public_id": public_id,
            "timestamp": timestamp,
            "overwrite": "true",
        }
        endpoint = f"{CLOUDINARY_API_BASE}/{self.cloud_name}/video/upload"
        with video_path.open("rb") as video_file:
            response = requests.post(
                endpoint,
                data=self._signed_fields(parameters),
                files={"file": (video_path.name, video_file, "video/mp4")},
                timeout=(15, 300),
            )
        response.raise_for_status()
        secure_url = response.json().get("secure_url")
        if not isinstance(secure_url, str) or not secure_url.startswith("https://"):
            raise ValueError("Cloudinary upload did not return a public HTTPS video URL.")
        return secure_url

    def delete(self, public_id: str) -> None:
        timestamp = str(int(time.time()))
        parameters = {
            "public_id": public_id,
            "timestamp": timestamp,
            "invalidate": "true",
        }
        endpoint = f"{CLOUDINARY_API_BASE}/{self.cloud_name}/video/destroy"
        response = requests.post(
            endpoint,
            data=self._signed_fields(parameters),
            timeout=(15, 60),
        )
        response.raise_for_status()
        result = response.json().get("result")
        if result not in {"ok", "not found"}:
            raise RuntimeError(f"Cloudinary did not confirm temporary video cleanup: {result}")


class InstagramReelsPublisher:
    def __init__(
        self,
        access_token: str,
        cloudinary: CloudinaryTemporaryVideo,
        graph_api_version: str = DEFAULT_GRAPH_API_VERSION,
        poll_interval: int = 10,
        timeout_seconds: int = 600,
    ):
        self.access_token = access_token
        self.cloudinary = cloudinary
        self.graph_api_version = graph_api_version
        self.poll_interval = poll_interval
        self.timeout_seconds = timeout_seconds
        self.graph_base = f"{GRAPH_API_BASE}/{graph_api_version}"

    @property
    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.access_token}"}

    def account(self) -> dict:
        return fetch_instagram_account(self.access_token, self.graph_api_version)

    def _create_container(self, account_id: str, video_url: str, caption: str) -> str:
        response = requests.post(
            f"{self.graph_base}/{account_id}/media",
            headers=self.headers,
            data={
                "media_type": "REELS",
                "video_url": video_url,
                "caption": caption,
            },
            timeout=(15, 60),
        )
        response.raise_for_status()
        container_id = response.json().get("id")
        if not isinstance(container_id, str) or not container_id:
            raise ValueError("Instagram did not return a Reel media container ID.")
        return container_id

    def _wait_until_ready(self, container_id: str) -> None:
        deadline = time.monotonic() + self.timeout_seconds
        while time.monotonic() < deadline:
            response = requests.get(
                f"{self.graph_base}/{container_id}",
                headers=self.headers,
                params={"fields": "status_code,status"},
                timeout=(15, 60),
            )
            response.raise_for_status()
            status_data = response.json()
            status = str(status_data.get("status_code", "")).upper()
            if status == "FINISHED":
                return
            if status in {"ERROR", "EXPIRED"}:
                raise RuntimeError(
                    f"Instagram Reel processing ended with {status}: "
                    f"{status_data.get('status', 'no details provided')}"
                )
            time.sleep(self.poll_interval)
        raise TimeoutError(
            f"Instagram Reel container {container_id} was not ready within "
            f"{self.timeout_seconds} seconds."
        )

    def _publish_container(self, account_id: str, container_id: str) -> str:
        response = requests.post(
            f"{self.graph_base}/{account_id}/media_publish",
            headers=self.headers,
            data={"creation_id": container_id},
            timeout=(15, 60),
        )
        response.raise_for_status()
        media_id = response.json().get("id")
        if not isinstance(media_id, str) or not media_id:
            raise ValueError("Instagram publish response did not contain a media ID.")
        return media_id

    def publish(
        self,
        video_path: Path,
        metadata_path: Path,
        run_id: str = "",
        fallback_caption: str = "",
    ) -> str:
        if not video_path.is_file():
            raise FileNotFoundError(f"Rendered video not found: {video_path}")
        if video_path.stat().st_size == 0:
            raise ValueError(f"Rendered video is empty: {video_path}")

        account = self.account()
        caption = load_instagram_caption(metadata_path, fallback_caption)
        public_id = f"story-tellers-reels/{run_id or uuid.uuid4().hex}"
        uploaded_to_cloudinary = False
        try:
            video_url = self.cloudinary.upload(video_path, public_id)
            uploaded_to_cloudinary = True
            container_id = self._create_container(account["id"], video_url, caption)
            self._wait_until_ready(container_id)
            media_id = self._publish_container(account["id"], container_id)
            username = account.get("username")
            account_label = f"@{username}" if username else f"account {account['id']}"
            print(f"Published Instagram Reel for {account_label} (media ID: {media_id}).")
            return media_id
        finally:
            if uploaded_to_cloudinary:
                self.cloudinary.delete(public_id)
                print("Removed temporary public video copy from Cloudinary.")


def build_publisher_from_environment() -> InstagramReelsPublisher:
    access_token = _required_environment(("INSTAGRAM_ACCESS_TOKEN",))["INSTAGRAM_ACCESS_TOKEN"]
    cloud_name, api_key, api_secret = cloudinary_credentials_from_environment()
    return InstagramReelsPublisher(
        access_token=access_token,
        cloudinary=CloudinaryTemporaryVideo(cloud_name, api_key, api_secret),
        graph_api_version=instagram_graph_api_version(),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Publish a rendered video as an Instagram Reel.")
    parser.add_argument("--video", type=Path, default=Path("final_hindi_short.mp4"))
    parser.add_argument("--metadata", type=Path, default=Path("video_meta.json"))
    parser.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID", ""))
    parser.add_argument("--caption", default=os.environ.get("INSTAGRAM_CAPTION", ""))
    args = parser.parse_args(argv)

    access_token = os.environ.get("INSTAGRAM_ACCESS_TOKEN", "").strip()
    if not access_token:
        print(
            "::warning::Instagram Reel upload skipped; configure the "
            "INSTAGRAM_ACCESS_TOKEN GitHub Actions secret."
        )
        return

    try:
        cloudinary_credentials_from_environment()
    except RuntimeError as error:
        account = fetch_instagram_account(access_token, instagram_graph_api_version())
        account_label = f"@{account['username']}" if account.get("username") else account["id"]
        print(f"Instagram access token is valid for {account_label}.")
        print(
            "::warning::Instagram Reel upload skipped; configure the CLOUDINARY_URL "
            "GitHub Actions secret (or the three CLOUDINARY_CLOUD_NAME/API_KEY/API_SECRET secrets)."
        )
        return

    build_publisher_from_environment().publish(
        args.video,
        args.metadata,
        args.run_id,
        fallback_caption=args.caption,
    )


if __name__ == "__main__":
    main()
