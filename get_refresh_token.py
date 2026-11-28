from google_auth_oauthlib.flow import InstalledAppFlow

# The scope required to upload videos to YouTube
SCOPES = ['https://www.googleapis.com/auth/youtube.upload']

def main():
    # Load the credentials downloaded from Google Cloud Console
    flow = InstalledAppFlow.from_client_secrets_file(
        'client_secret.json', 
        scopes=SCOPES
    )
    
    # This opens a local server and your web browser for authentication
    credentials = flow.run_local_server(port=0)
    
    # Print the Refresh Token to your terminal
    print("\n" + "="*50)
    print("YOUR YOUTUBE_REFRESH_TOKEN IS:")
    print(credentials.refresh_token)
    print("="*50 + "\n")
    print("Copy the token above and save it securely in GitHub Secrets.")

if __name__ == '__main__':
    main()