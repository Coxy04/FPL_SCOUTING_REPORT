"""YouTube upload. Needs YT_CLIENT_ID, YT_CLIENT_SECRET and YT_REFRESH_TOKEN (see video/SETUP.md)."""
import os

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

SCOPES = ["https://www.googleapis.com/auth/youtube.upload", "https://www.googleapis.com/auth/youtube.readonly",
          "https://www.googleapis.com/auth/yt-analytics.readonly"]


def service(name="youtube", version="v3"):
    creds = Credentials(None, refresh_token=os.environ["YT_REFRESH_TOKEN"], token_uri="https://oauth2.googleapis.com/token",
                        client_id=os.environ["YT_CLIENT_ID"], client_secret=os.environ["YT_CLIENT_SECRET"], scopes=SCOPES)
    return build(name, version, credentials=creds, cache_discovery=False)


def upload(yt, path, title, description, tags, thumbnail=None):
    """Upload one file and return (video id, the privacy YouTube actually gave it)."""
    body = {
        "snippet": {"title": title[:100], "description": description[:4900], "tags": tags, "categoryId": "17",  # Sports
                    "defaultLanguage": "en-GB", "defaultAudioLanguage": "en-GB"},
        "status": {"privacyStatus": os.environ.get("YT_PRIVACY") or "public", "selfDeclaredMadeForKids": False,
                   "containsSyntheticMedia": True},   # the narration is an AI voice, so declare it
    }
    request = yt.videos().insert(part="snippet,status", body=body,
                                 media_body=MediaFileUpload(str(path), mimetype="video/mp4", chunksize=8 << 20, resumable=True))
    response = None
    while response is None:
        _, response = request.next_chunk(num_retries=5)
    video_id = response["id"]
    if thumbnail:
        try:
            yt.thumbnails().set(videoId=video_id, media_body=MediaFileUpload(str(thumbnail))).execute(num_retries=3)
        except Exception as exc:   # an unverified channel cannot set thumbnails; the video itself is already up
            print(f"::warning::Thumbnail not set ({exc}). Verify the channel's phone number at youtube.com/verify.")
    items = yt.videos().list(part="status", id=video_id).execute(num_retries=3)["items"]
    return video_id, items[0]["status"]["privacyStatus"] if items else "unknown"
