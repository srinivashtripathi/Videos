"""YouTube viral trend crawler - finds trending/viral videos by niche with engagement metrics."""
import os
import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError


@dataclass
class ViralVideo:
    video_id: str
    title: str
    channel_id: str
    channel_title: str
    published_at: str
    view_count: int
    like_count: int
    comment_count: int
    duration: str
    tags: List[str]
    description: str
    category_id: str
    topic_categories: List[str]
    engagement_rate: float
    views_per_hour: float
    viral_score: float


class ViralTrendCrawler:
    """Crawls YouTube for viral/trending videos in specified niches."""
    
    NICHE_KEYWORDS = {
        "science": [
            "science explained", "how it works", "physics", "chemistry", "biology",
            "space", "astronomy", "anatomy", "neuroscience", "quantum",
            "science facts", "mind blown", "did you know"
        ],
        "technology": [
            "how it works", "engineering", "technology explained", "future tech",
            "ai explained", "robotics", "nanotechnology", "innovation"
        ],
        "health": [
            "how your body works", "medical explained", "anatomy", "physiology",
            "health facts", "medical animation", "organ", "cellular"
        ],
        "space": [
            "space facts", "universe", "planets", "black hole", "nasa",
            "space exploration", "astronomy", "cosmos", "galaxy"
        ],
        "education": [
            "explained simply", "learn in 60 seconds", "crash course",
            "minute physics", "kurzgesagt style", "animated explanation"
        ]
    }
    
    VIRAL_THRESHOLDS = {
        "min_views": 100_000,
        "min_engagement_rate": 0.03,  # 3%
        "min_views_per_hour": 1000,
        "min_viral_score": 50
    }
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.environ.get("YOUTUBE_API_KEY")
        if not self.api_key:
            raise ValueError("YOUTUBE_API_KEY environment variable required")
        self.youtube = build("youtube", "v3", developerKey=self.api_key)
        self.cache_dir = Path("viral_cache")
        self.cache_dir.mkdir(exist_ok=True)
    
    def search_viral_videos(self, niche: str, max_results: int = 50, 
                           days_back: int = 30) -> List[ViralVideo]:
        """Search for viral videos in a niche."""
        keywords = self.NICHE_KEYWORDS.get(niche.lower(), [niche])
        all_videos = []
        
        for keyword in keywords[:5]:  # Limit API calls
            try:
                videos = self._search_keyword(keyword, max_results // len(keywords[:5]), days_back)
                all_videos.extend(videos)
            except HttpError as e:
                print(f"API error for keyword '{keyword}': {e}")
                continue
        
        # Deduplicate by video_id
        seen = set()
        unique_videos = []
        for v in all_videos:
            if v.video_id not in seen:
                seen.add(v.video_id)
                unique_videos.append(v)
        
        # Filter for viral potential
        viral_videos = [v for v in unique_videos if self._is_viral(v)]
        
        # Sort by viral score
        viral_videos.sort(key=lambda x: x.viral_score, reverse=True)
        
        return viral_videos[:max_results]
    
    def _search_keyword(self, keyword: str, max_results: int, days_back: int) -> List[ViralVideo]:
        """Search for videos by keyword."""
        published_after = (datetime.utcnow() - timedelta(days=days_back)).isoformat() + "Z"
        
        search_response = self.youtube.search().list(
            q=keyword,
            part="id,snippet",
            type="video",
            maxResults=min(max_results, 50),
            order="viewCount",
            publishedAfter=published_after,
            videoDuration="short",  # Under 4 minutes for Shorts
            relevanceLanguage="en"
        ).execute()
        
        video_ids = [item["id"]["videoId"] for item in search_response.get("items", [])]
        if not video_ids:
            return []
        
        return self._get_video_details(video_ids)
    
    def _get_video_details(self, video_ids: List[str]) -> List[ViralVideo]:
        """Get detailed statistics for videos."""
        videos_response = self.youtube.videos().list(
            part="snippet,statistics,contentDetails,topicDetails",
            id=','.join(video_ids)
        ).execute()
        
        videos = []
        for item in videos_response.get("items", []):
            video = self._parse_video(item)
            if video:
                videos.append(video)
        return videos
    
    def _parse_video(self, item: Dict) -> Optional[ViralVideo]:
        """Parse video data into ViralVideo object."""
        try:
            stats = item.get("statistics", {})
            snippet = item.get("snippet", {})
            content = item.get("contentDetails", {})
            
            view_count = int(stats.get("viewCount", 0))
            like_count = int(stats.get("likeCount", 0))
            comment_count = int(stats.get("commentCount", 0))
            
            # Calculate engagement metrics
            published = datetime.fromisoformat(snippet["publishedAt"].replace("Z", "+00:00"))
            hours_since = (datetime.utcnow() - published.replace(tzinfo=None)).total_seconds() / 3600
            views_per_hour = view_count / max(hours_since, 1)
            
            engagement_rate = (like_count + comment_count) / max(view_count, 1)
            
            # Viral score: weighted combination of metrics
            viral_score = (
                min(view_count / 1_000_000, 10) * 30 +  # Views weight
                min(engagement_rate * 100, 10) * 30 +    # Engagement weight
                min(views_per_hour / 10000, 10) * 25 +   # Velocity weight
                min(comment_count / 10000, 10) * 15      # Discussion weight
            )
            
            return ViralVideo(
                video_id=item["id"],
                title=snippet["title"],
                channel_id=snippet["channelId"],
                channel_title=snippet["channelTitle"],
                published_at=snippet["publishedAt"],
                view_count=view_count,
                like_count=like_count,
                comment_count=comment_count,
                duration=content.get("duration", ""),
                tags=snippet.get("tags", []),
                description=snippet.get("description", "")[:500],
                category_id=snippet.get("categoryId", ""),
                topic_categories=item.get("topicDetails", {}).get("topicCategories", []),
                engagement_rate=engagement_rate,
                views_per_hour=views_per_hour,
                viral_score=viral_score
            )
        except Exception as e:
            print(f"Error parsing video: {e}")
            return None
    
    def _is_viral(self, video: ViralVideo) -> bool:
        """Check if video meets viral thresholds."""
        return (
            video.view_count >= self.VIRAL_THRESHOLDS["min_views"] and
            video.engagement_rate >= self.VIRAL_THRESHOLDS["min_engagement_rate"] and
            video.views_per_hour >= self.VIRAL_THRESHOLDS["min_views_per_hour"] and
            video.viral_score >= self.VIRAL_THRESHOLDS["min_viral_score"]
        )
    
    def get_trending_channels(self, niche: str, max_results: int = 20) -> List[Dict]:
        """Find top channels in a niche by viral video count."""
        viral_videos = self.search_viral_videos(niche, max_results=100)
        
        channel_stats = {}
        for video in viral_videos:
            cid = video.channel_id
            if cid not in channel_stats:
                channel_stats[cid] = {
                    "channel_id": cid,
                    "channel_title": video.channel_title,
                    "viral_videos": 0,
                    "total_views": 0,
                    "avg_viral_score": 0
                }
            channel_stats[cid]["viral_videos"] += 1
            channel_stats[cid]["total_views"] += video.view_count
            channel_stats[cid]["avg_viral_score"] += video.viral_score
        
        for stats in channel_stats.values():
            stats["avg_viral_score"] /= stats["viral_videos"]
        
        sorted_channels = sorted(
            channel_stats.values(), 
            key=lambda x: x["viral_videos"], 
            reverse=True
        )
        return sorted_channels[:max_results]
    
    def save_results(self, videos: List[ViralVideo], niche: str):
        """Save results to cache."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = self.cache_dir / f"viral_{niche}_{timestamp}.json"
        data = {
            "niche": niche,
            "timestamp": datetime.now().isoformat(),
            "count": len(videos),
            "videos": [asdict(v) for v in videos]
        }
        filepath.write_text(json.dumps(data, indent=2))
        print(f"Saved {len(videos)} viral videos to {filepath}")
    
    def load_latest(self, niche: str) -> List[ViralVideo]:
        """Load latest cached results."""
        files = list(self.cache_dir.glob(f"viral_{niche}_*.json"))
        if not files:
            return []
        latest = max(files, key=lambda f: f.stat().st_mtime)
        data = json.loads(latest.read_text())
        return [ViralVideo(**v) for v in data["videos"]]


def main():
    import argparse
    parser = argparse.ArgumentParser(description="YouTube Viral Trend Crawler")
    parser.add_argument("--niche", required=True, choices=["science", "technology", "health", "space", "education", "all"])
    parser.add_argument("--max-results", type=int, default=50)
    parser.add_argument("--days-back", type=int, default=30)
    parser.add_argument("--output", help="Output JSON file")
    parser.add_argument("--channels", action="store_true", help="Also get top channels")
    args = parser.parse_args()
    
    crawler = ViralTrendCrawler()
    niches = [args.niche] if args.niche != "all" else ["science", "technology", "health", "space", "education"]
    
    all_results = {}
    for niche in niches:
        print(f"\nCrawling viral {niche} videos...")
        videos = crawler.search_viral_videos(niche, args.max_results, args.days_back)
        crawler.save_results(videos, niche)
        all_results[niche] = videos
        
        print(f"Found {len(videos)} viral {niche} videos")
        for i, v in enumerate(videos[:5]):
            print(f"  {i+1}. {v.title[:60]}... ({v.view_count:,} views, {v.viral_score:.1f} score)")
        
        if args.channels:
            channels = crawler.get_trending_channels(niche)
            print(f"\nTop {niche} channels:")
            for i, ch in enumerate(channels[:5]):
                print(f"  {i+1}. {ch['channel_title']} - {ch['viral_videos']} viral videos")
    
    if args.output:
        output_data = {k: [asdict(v) for v in vids] for k, vids in all_results.items()}
        Path(args.output).write_text(json.dumps(output_data, indent=2))


if __name__ == "__main__":
    main()