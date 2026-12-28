# Setup

The server is GitHub Actions: `.github/workflows/weekly_video.yml`. Every 2 hours it asks whether a video is due. When the
deadline is 3-30 hours away and last gameweek's points are final, it runs the model, updates the dashboard, writes the
script, voices it, animates it, and posts the video and the Short. Nothing uploads until step 5.

Scheduled runs only start once this branch is merged into `main`.

## 1. Script writer (Claude)
Create an API key at console.anthropic.com and add it as the secret `ANTHROPIC_API_KEY`.

Secrets go in: the repo on GitHub, Settings, Secrets and variables, Actions, New repository secret.

## 2. The voice (free, nothing to set up)
Kokoro runs on the server: no account, key or fee, and its licence (Apache 2.0) allows videos that earn money. Change the
speaker with `VOICE` in `voice.py`. If a name is said wrongly, add it to `pronunciations.json`.
To hear it on your own computer: `pip install -r requirements-voice.txt` (Python 3.12 or older).

## 3. YouTube access
1. In console.cloud.google.com create a project. Enable **YouTube Data API v3** and **YouTube Analytics API**.
2. OAuth consent screen: External, add yourself, then press **Publish app** so it says "In production". Left on "Testing",
   the login expires after 7 days and uploads stop.
3. Credentials, Create, OAuth client ID, **Desktop app**. Download the JSON.
4. On your own computer: `pip install google-auth-oauthlib`, then `python video/get_youtube_token.py client_secret.json`.
5. Save the three printed values as the secrets `YT_CLIENT_ID`, `YT_CLIENT_SECRET` and `YT_REFRESH_TOKEN`. Then delete the JSON.
6. Verify your phone at youtube.com/verify, or custom thumbnails are refused.

## 4. Google's audit (start this first, it is the slow part)
Google locks uploads from unaudited API projects to **private**. Apply with the YouTube API Services audit form:
https://support.google.com/youtube/contact/yt_api_form. Until it passes, the run uploads, reports "YouTube set the video to
'private'", and is marked failed so you get an email. Reports say a locked video cannot be switched to public later, so
until then download the video from the run page and upload it by hand.

## 5. Switch it on
1. Actions, Weekly model and video, Run workflow, tick **force** only. Watch the draft (download it from the run page).
2. When you are happy, add the repository **variable** `AUTO_PUBLISH` = `true` (the Variables tab, next to Secrets).
   To rehearse with real uploads first, also set the variable `YT_PRIVACY` = `unlisted`.

To stop everything: set `AUTO_PUBLISH` to `false`.

`ODDS_API_KEY` is optional. Add it as a secret to keep the bookmaker odds you use locally.

## Each week
When the model changes, add an entry to `adjustments.md`: what changed, why, how it was tested, what to expect. The video
walks viewers through it. No entry means the video says nothing changed this week.

The public scoreboard starts at `SERIES_START` in `facts.py` (GW18). The first video made from there is the "how we built it"
launch; its material is `build_story.json`.

Add a few lines under `## GW<n>` in `my_views.md`. It is optional, but it is what makes the video yours (your opinion of the model's picks, not your own team), and it is the best
protection against YouTube's rule on mass-produced content.

If you also run `refresh_dashboard.ps1` on your PC, run `git pull` first, because the server now commits to the same files.

## Safety stops
A video is not published if: any number in the script is not in the data; a second Claude pass finds an unsupported claim;
team news cites a page that was not in the search results; the data is for the wrong gameweek; the voice did not load;
or that gameweek is already published. GitHub emails you when a run fails.

## Try it locally
    pip install -r requirements-video.txt
    npm ci --prefix video/studio
    python -m video.make --facts tests/data/gw18_launch_facts.json --script tests/data/gw18_launch_script.json
    npm run studio --prefix video/studio     # live preview for trying animation ideas
