"""Run once on your own computer to let the server upload to your channel:

    pip install google-auth-oauthlib
    python video/get_youtube_token.py client_secret.json

A browser opens; sign in with the channel's Google account. Save the three printed values as GitHub secrets.
"""
import json
import sys

from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES = ["https://www.googleapis.com/auth/youtube.upload", "https://www.googleapis.com/auth/youtube.readonly",
          "https://www.googleapis.com/auth/yt-analytics.readonly"]

if __name__ == "__main__":
    creds = InstalledAppFlow.from_client_secrets_file(sys.argv[1], SCOPES).run_local_server(port=0, access_type="offline", prompt="consent")
    client = json.load(open(sys.argv[1]))["installed"]
    print(f"YT_CLIENT_ID={client['client_id']}\nYT_CLIENT_SECRET={client['client_secret']}\nYT_REFRESH_TOKEN={creds.refresh_token}")
