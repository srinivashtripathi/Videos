from google_auth_oauthlib.flow import InstalledAppFlow

# Upload permission plus permission to change privacy on existing videos.
SCOPES = [
    'https://www.googleapis.com/auth/youtube.upload',
    'https://www.googleapis.com/auth/youtube.force-ssl',
]

def main():
    # Load the credentials downloaded from Google Cloud Console
    flow = InstalledAppFlow.from_client_secrets_file(
        'client_secret.json', 
        scopes=SCOPES
    )
    
    # This opens a local server and your web browser for authentication
    credentials = flow.run_local_server(port=0, access_type="offline", prompt="consent")
    if not credentials.refresh_token:
        raise RuntimeError(
            "Google did not return a refresh token. Reauthorize with the matching "
            "OAuth client before updating YOUTUBE_REFRESH_TOKEN."
        )
    
    # Print the Refresh Token to your terminal
    print("\n" + "="*50)
    print("YOUR YOUTUBE_REFRESH_TOKEN IS:")
    print(credentials.refresh_token)
    print("="*50 + "\n")
    print("Copy the token above and save it securely in GitHub Secrets.")

if __name__ == '__main__':
    main()