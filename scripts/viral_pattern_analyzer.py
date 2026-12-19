"""Viral pattern analyzer - extracts viral patterns from trending videos."""
import re
import json
from pathlib import Path
from collections import Counter
from typing import List, Dict, Any
from dataclasses import dataclass, asdict
from viral_trend_crawler import ViralVideo


@dataclass
class ViralPattern:
    pattern_type: str  # title_hook, thumbnail_element, topic, format, structure
    pattern: str
    frequency: int
    avg_viral_score: float
    examples: List[str]


class ViralPatternAnalyzer:
    """Analyzes viral videos to extract patterns that drive virality."""
    
    # Title hook patterns
    HOOK_PATTERNS = [
        (r"^How (to|does|is) .+", "how_to"),
        (r"^Why .+\?", "why_question"),
        (r"^What (happens|if|is) .+\?", "what_question"),
        (r"^\d+ (Things|Facts|Ways|Signs|Reasons)", "numbered_list"),
        (r"^(Stop|Don't|Never|Always) .+", "imperative"),
        (r"^(The Truth About|The Real Reason|What They Don't Tell You)", "secret_reveal"),
        (r"^(This|That) (Will|Can|Could) .+", "prediction"),
        (r"^(You're|You Are) (Doing|Using|Thinking) .+ Wrong", "correction"),
        (r"^\d+ (Seconds|Minutes|Hours) .+", "time_based"),
        (r"^(Biggest|Smallest|Fastest|Slowest|Most|Least) .+", "superlative"),
    ]
    
    # Viral topic clusters
    TOPIC_CLUSTERS = {
        "mind_blowing": ["mind blown", "unbelievable", "insane", "crazy", "wild", "shocking"],
        "counter_intuitive": ["wrong", "myth", "misconception", "actually", "surprisingly", "opposite"],
        "practical_value": ["how to", "tutorial", "guide", "tips", "tricks", "hacks", "save money"],
        "fear_curiosity": ["dangerous", "deadly", "kills", "warning", "avoid", "never do"],
        "identity_relatability": ["you", "your", "we all", "everyone", "nobody", "always"],
        "authority_proof": ["scientists", "experts", "study", "research", "proven", "data shows"],
        "visual_spectacle": ["animation", "3d", "simulation", "time lapse", "microscopic", "macro"],
        "story_narrative": ["story", "history", "discovered", "found", "journey", "adventure"],
    }
    
    # Format indicators
    FORMAT_INDICATORS = {
        "animation_3d": ["3d animation", "3d", "rendered", "simulation", "blender", "c4d", "maya"],
        "whiteboard": ["whiteboard", "drawing", "sketch", "hand drawn"],
        "motion_graphics": ["motion graphics", "after effects", "infographic"],
        "live_action": ["real footage", "camera", "filmed", "recorded"],
        "screen_recording": ["screen", "coding", "desktop", "recording"],
    }
    
    def __init__(self, videos: List[ViralVideo]):
        self.videos = videos
    
    def analyze_all(self) -> Dict[str, Any]:
        """Run complete viral pattern analysis."""
        return {
            "title_hooks": self.analyze_title_hooks(),
            "topic_clusters": self.analyze_topic_clusters(),
            "formats": self.analyze_formats(),
            "title_structure": self.analyze_title_structure(),
            "keywords": self.extract_viral_keywords(),
            "optimal_length": self.analyze_duration(),
            "posting_time": self.analyze_posting_patterns(),
            "channel_patterns": self.analyze_channel_patterns(),
            "engagement_drivers": self.analyze_engagement_drivers(),
        }
    
    def analyze_title_hooks(self) -> List[ViralPattern]:
        """Analyze title hook patterns."""
        hook_counter = Counter()
        hook_scores = Counter()
        hook_examples = {}
        
        for video in self.videos:
            title = video.title.lower()
            for pattern_regex, pattern_name in self.HOOK_PATTERNS:
                if re.match(pattern_regex, title, re.IGNORECASE):
                    hook_counter[pattern_name] += 1
                    hook_scores[pattern_name] += video.viral_score
                    if pattern_name not in hook_examples:
                        hook_examples[pattern_name] = []
                    if len(hook_examples[pattern_name]) < 3:
                        hook_examples[pattern_name].append(video.title)
        
        patterns = []
        for pattern_name, count in hook_counter.most_common():
            avg_score = hook_scores[pattern_name] / count
            patterns.append(ViralPattern(
                pattern_type="title_hook",
                pattern=pattern_name,
                frequency=count,
                avg_viral_score=avg_score,
                examples=hook_examples.get(pattern_name, [])
            ))
        return patterns
    
    def analyze_topic_clusters(self) -> List[ViralPattern]:
        """Analyze which topic clusters drive virality."""
        cluster_counter = Counter()
        cluster_scores = Counter()
        cluster_examples = {}
        
        for video in self.videos:
            text = (video.title + " " + video.description).lower()
            tags_text = " ".join(video.tags).lower()
            full_text = text + " " + tags_text
            
            for cluster_name, keywords in self.TOPIC_CLUSTERS.items():
                if any(kw in full_text for kw in keywords):
                    cluster_counter[cluster_name] += 1
                    cluster_scores[cluster_name] += video.viral_score
                    if cluster_name not in cluster_examples:
                        cluster_examples[cluster_name] = []
                    if len(cluster_examples[cluster_name]) < 3:
                        cluster_examples[cluster_name].append(video.title)
        
        patterns = []
        for cluster_name, count in cluster_counter.most_common():
            avg_score = cluster_scores[cluster_name] / count
            patterns.append(ViralPattern(
                pattern_type="topic_cluster",
                pattern=cluster_name,
                frequency=count,
                avg_viral_score=avg_score,
                examples=cluster_examples.get(cluster_name, [])
            ))
        return patterns
    
    def analyze_formats(self) -> List[ViralPattern]:
        """Analyze video formats that perform well."""
        format_counter = Counter()
        format_scores = Counter()
        format_examples = {}
        
        for video in self.videos:
            text = (video.title + " " + video.description).lower()
            for format_name, keywords in self.FORMAT_INDICATORS.items():
                if any(kw in text for kw in keywords):
                    format_counter[format_name] += 1
                    format_scores[format_name] += video.viral_score
                    if format_name not in format_examples:
                        format_examples[format_name] = []
                    if len(format_examples[format_name]) < 3:
                        format_examples[format_name].append(video.title)
        
        patterns = []
        for format_name, count in format_counter.most_common():
            avg_score = format_scores[format_name] / count
            patterns.append(ViralPattern(
                pattern_type="format",
                pattern=format_name,
                frequency=count,
                avg_viral_score=avg_score,
                examples=format_examples.get(format_name, [])
            ))
        return patterns
    
    def analyze_title_structure(self) -> Dict[str, Any]:
        """Analyze structural patterns in viral titles."""
        lengths = []
        caps_count = 0
        emoji_count = 0
        punctuation = Counter()
        first_words = Counter()
        
        for video in self.videos:
            title = video.title
            lengths.append(len(title))
            caps_count += sum(1 for c in title if c.isupper())
            emoji_count += len(re.findall(r'[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF\U0001F1E0-\U0001F1FF]', title))
            
            for p in ['?', '!', ':', '|', '-', '...']:
                if p in title:
                    punctuation[p] += 1
            
            first_word = title.split()[0].lower() if title.split() else ""
            first_words[first_word] += 1
        
        return {
            "avg_length": sum(lengths) / len(lengths),
            "length_range": (min(lengths), max(lengths)),
            "avg_caps_per_title": caps_count / len(self.videos),
            "emoji_usage_rate": emoji_count / len(self.videos),
            "punctuation_usage": dict(punctuation),
            "top_first_words": dict(first_words.most_common(10)),
        }
    
    def extract_viral_keywords(self, top_n: int = 50) -> List[Dict[str, Any]]:
        """Extract keywords that correlate with high viral scores."""
        word_scores = Counter()
        word_counts = Counter()
        
        for video in self.videos:
            text = (video.title + " " + video.description).lower()
            words = re.findall(r'\b[a-z]{3,}\b', text)
            for word in words:
                word_counts[word] += 1
                word_scores[word] += video.viral_score
        
        # Filter words that appear in at least 3 videos
        keywords = []
        for word, count in word_counts.items():
            if count >= 3:
                avg_score = word_scores[word] / count
                keywords.append({
                    "keyword": word,
                    "frequency": count,
                    "avg_viral_score": avg_score,
                    "score_per_occurrence": avg_score / count
                })
        
        # Sort by viral score impact
        keywords.sort(key=lambda x: x["avg_viral_score"], reverse=True)
        return keywords[:top_n]
    
    def analyze_duration(self) -> Dict[str, Any]:
        """Analyze optimal video duration for virality."""
        durations = []
        for video in self.videos:
            dur = video.duration
            # Parse ISO 8601 duration (PT1M30S)
            match = re.match(r'PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?', dur)
            if match:
                h, m, s = match.groups()
                total_seconds = (int(h or 0) * 3600) + (int(m or 0) * 60) + (int(s or 0))
                durations.append(total_seconds)
        
        if not durations:
            return {}
        
        return {
            "avg_seconds": sum(durations) / len(durations),
            "median_seconds": sorted(durations)[len(durations) // 2],
            "range": (min(durations), max(durations)),
            "under_60s": sum(1 for d in durations if d <= 60),
            "60_to_120s": sum(1 for d in durations if 60 < d <= 120),
            "over_120s": sum(1 for d in durations if d > 120),
        }
    
    def analyze_posting_patterns(self) -> Dict[str, Any]:
        """Analyze optimal posting times."""
        hours = []
        days = []
        for video in self.videos:
            dt = datetime.fromisoformat(video.published_at.replace("Z", "+00:00"))
            hours.append(dt.hour)
            days.append(dt.strftime("%A"))
        
        return {
            "best_hours_utc": dict(Counter(hours).most_common(5)),
            "best_days": dict(Counter(days).most_common()),
        }
    
    def analyze_channel_patterns(self) -> List[Dict[str, Any]]:
        """Analyze patterns among top viral channels."""
        channel_stats = {}
        for video in self.videos:
            cid = video.channel_id
            if cid not in channel_stats:
                channel_stats[cid] = {
                    "channel_title": video.channel_title,
                    "videos": 0,
                    "total_views": 0,
                    "total_score": 0,
                    "subscribers_est": 0
                }
            channel_stats[cid]["videos"] += 1
            channel_stats[cid]["total_views"] += video.view_count
            channel_stats[cid]["total_score"] += video.viral_score
        
        channels = []
        for cid, stats in channel_stats.items():
            stats["channel_id"] = cid
            stats["avg_viral_score"] = stats["total_score"] / stats["videos"]
            stats["avg_views"] = stats["total_views"] / stats["videos"]
            channels.append(stats)
        
        channels.sort(key=lambda x: x["avg_viral_score"], reverse=True)
        return channels[:20]
    
    def analyze_engagement_drivers(self) -> Dict[str, Any]:
        """Analyze what drives engagement (likes, comments)."""
        high_engagement = [v for v in self.videos if v.engagement_rate > 0.05]
        low_engagement = [v for v in self.videos if v.engagement_rate < 0.02]
        
        def get_common_words(videos_list, n=20):
            words = Counter()
            for v in videos_list:
                words.update(re.findall(r'\b[a-z]{4,}\b', (v.title + " " + v.description).lower()))
            return words.most_common(n)
        
        return {
            "high_engagement_keywords": get_common_words(high_engagement),
            "low_engagement_keywords": get_common_words(low_engagement),
            "high_engagement_count": len(high_engagement),
            "low_engagement_count": len(low_engagement),
            "avg_engagement_rate": sum(v.engagement_rate for v in self.videos) / len(self.videos),
        }
    
    def save_report(self, report: Dict[str, Any], output_path: Path):
        """Save analysis report."""
        # Convert dataclasses to dicts
        serializable = {}
        for key, value in report.items():
            if isinstance(value, list) and value and hasattr(value[0], '__dataclass_fields__'):
                serializable[key] = [asdict(v) for v in value]
            else:
                serializable[key] = value
        
        output_path.write_text(json.dumps(serializable, indent=2))
        print(f"Analysis report saved to {output_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Viral Pattern Analyzer")
    parser.add_argument("--input", required=True, help="Input JSON file from viral_trend_crawler")
    parser.add_argument("--output", help="Output analysis report JSON")
    args = parser.parse_args()
    
    data = json.loads(Path(args.input).read_text())
    videos = []
    for niche, niche_videos in data.items():
        for v in niche_videos:
            videos.append(ViralVideo(**v))
    
    analyzer = ViralPatternAnalyzer(videos)
    report = analyzer.analyze_all()
    
    if args.output:
        analyzer.save_report(report, Path(args.output))
    else:
        print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()