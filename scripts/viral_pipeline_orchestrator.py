"""Viral Pipeline Orchestrator - End-to-end viral video production from trends to YouTube."""
import json
import subprocess
import sys
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import argparse


class ViralPipelineOrchestrator:
    """Orchestrates the full viral video production pipeline."""
    
    def __init__(self, config_path: Path = None):
        self.config = self._load_config(config_path)
        self.project_root = Path(__file__).parent.parent
        
    def _load_config(self, config_path: Path) -> Dict:
        default_config = {
            "niches": ["biology", "space", "technology", "physics", "chemistry"],
            "viral_thresholds": {
                "min_views": 100_000,
                "min_engagement_rate": 0.03,
                "min_viral_score": 50
            },
            "production": {
                "blender_samples": 64,
                "max_duration_seconds": 60,
                "fps": 30,
                "resolution": [1080, 1920]
            },
            "youtube": {
                "privacy_status": "public",
                "category_id": "27",  # Education
                "auto_publish": True
            },
            "scheduling": {
                "crawl_frequency_hours": 24,
                "production_batch_size": 3,
                "upload_frequency_hours": 12
            }
        }
        
        if config_path and config_path.exists():
            user_config = json.loads(config_path.read_text())
            default_config.update(user_config)
        
        return default_config
    
    def run_full_pipeline(self, niche: str = "auto", force: bool = False) -> Dict:
        """Run the complete viral pipeline from trend detection to YouTube upload."""
        results = {
            "started_at": datetime.now().isoformat(),
            "niche": niche,
            "steps": {}
        }
        
        print("=" * 60)
        print("VIRAL PIPELINE ORCHESTRATOR")
        print("=" * 60)
        
        # Step 1: Crawl viral trends
        print("\n[1/6] Crawling viral trends...")
        trends_result = self.crawl_trends(niche)
        results["steps"]["crawl"] = trends_result
        
        # Step 2: Analyze viral patterns
        print("\n[2/6] Analyzing viral patterns...")
        analysis_result = self.analyze_patterns(trends_result)
        results["steps"]["analysis"] = analysis_result
        
        # Step 3: Generate viral ideas
        print("\n[3/6] Generating viral video ideas...")
        ideas_result = self.generate_ideas(analysis_result)
        results["steps"]["ideas"] = ideas_result
        
        # Step 4: Select best ideas for production
        print("\n[4/6] Selecting best ideas for production...")
        selected = self.select_for_production(ideas_result)
        results["steps"]["selection"] = {"selected": selected}
        
        # Step 5: Produce videos
        print("\n[5/6] Producing videos...")
        production_results = []
        for idea in selected:
            print(f"  Producing: {idea['title']}")
            prod_result = self.produce_video(idea)
            production_results.append(prod_result)
        results["steps"]["production"] = {"results": production_results}
        
        # Step 6: Upload to YouTube
        print("\n[6/6] Uploading to YouTube...")
        upload_results = []
        for prod in production_results:
            if prod.get("success"):
                upload = self.upload_to_youtube(prod)
                upload_results.append(upload)
        results["steps"]["upload"] = {"results": upload_results}
        
        results["completed_at"] = datetime.now().isoformat()
        results["summary"] = self._generate_summary(results)
        
        # Save pipeline report
        self._save_report(results)
        
        return results
    
    def crawl_trends(self, niche: str) -> Dict:
        """Run viral trend crawler."""
        niches = [niche] if niche != "auto" else self.config["niches"]
        all_videos = {}
        
        for n in niches:
            print(f"  Crawling {n} trends...")
            try:
                cmd = [
                    sys.executable, "scripts/viral_trend_crawler.py",
                    "--niche", n,
                    "--max-results", "50",
                    "--days-back", "30"
                ]
                result = subprocess.run(cmd, capture_output=True, text=True, cwd=self.project_root, timeout=300)
                
                # Load cached results
                cache_dir = self.project_root / "viral_cache"
                files = list(self.project_root.glob(f"viral_cache/viral_{n}_*.json"))
                if files:
                    latest = max(files, key=lambda f: f.stat().st_mtime)
                    data = json.loads(latest.read_text())
                    all_videos[n] = data["videos"]
                    print(f"  Found {len(data['videos'])} viral {n} videos")
            except Exception as e:
                print(f"  Error crawling {n}: {e}")
                all_videos[n] = []
        
        return {"niches_crawled": list(all_videos.keys()), "total_videos": sum(len(v) for v in all_videos.values())}
    
    def analyze_patterns(self, trends_result: Dict) -> Dict:
        """Analyze viral patterns from crawled data."""
        # Combine all videos
        all_videos = []
        cache_dir = self.project_root / "viral_cache"
        for cache_file in cache_dir.glob("viral_*.json"):
            data = json.loads(cache_file.read_text())
            for v in data["videos"]:
                from scripts.viral_trend_crawler import ViralVideo
                all_videos.append(v)
        
        if not all_videos:
            print("  No viral videos found for analysis")
            return {"patterns": {}}
        
        # Run pattern analyzer
        try:
            from scripts.viral_pattern_analyzer import ViralPatternAnalyzer
            from scripts.viral_trend_crawler import ViralVideo
            
            viral_videos = [ViralVideo(**v) for v in all_videos]
            analyzer = ViralPatternAnalyzer(viral_videos)
            report = analyzer.analyze_all()
            
            # Save analysis
            report_path = self.project_root / "viral_analysis_report.json"
            analyzer.save_report(report, self.project_root / "viral_analysis_report.json")
            
            return {"patterns_found": len(report), "report_path": str(self.project_root / "viral_analysis_report.json")}
        except Exception as e:
            print(f"  Analysis error: {e}")
            return {"error": str(e)}
    
    def generate_ideas(self, analysis_result: Dict) -> Dict:
        """Generate viral video ideas from analysis."""
        all_ideas = []
        
        for niche in self.config["niches"]:
            try:
                cmd = [
                    sys.executable, "scripts/viral_idea_generator.py",
                    "--niche", niche,
                    "--count", "5",
                    "--analysis-input", str(self.project_root / "viral_analysis_report.json")
                ]
                result = subprocess.run(cmd, capture_output=True, text=True, cwd=self.project_root, timeout=120)
                
                # Load generated ideas
                idea_files = list(self.project_root.glob(f"viral_ideas_{niche}_*.json"))
                if idea_files:
                    latest = max(idea_files, key=lambda f: f.stat().st_mtime)
                    data = json.loads(latest.read_text())
                    all_ideas.extend(data.get("ideas", []))
                    
            except Exception as e:
                print(f"  Error generating ideas for {niche}: {e}")
        
        # Save combined ideas
        ideas_path = self.project_root / "viral_ideas_combined.json"
        combined = {
            "generated_at": datetime.now().isoformat(),
            "total": len(all_ideas),
            "ideas": all_ideas
        }
        ideas_path.write_text(json.dumps(combined, indent=2))
        
        return {"total_ideas": len(all_ideas), "ideas_path": str(ideas_path)}
    
    def select_for_production(self, ideas_result: Dict) -> List[Dict]:
        """Select best ideas for production based on viral score."""
        ideas_path = self.project_root / "viral_ideas_combined.json"
        if not ideas_path.exists():
            return []
        
        data = json.loads(ideas_path.read_text())
        ideas = data.get("ideas", [])
        
        # Sort by estimated viral score
        ideas.sort(key=lambda x: x.get("estimated_viral_score", 0), reverse=True)
        
        batch_size = self.config["production"]["production_batch_size"]
        selected = ideas[:batch_size]
        
        print(f"  Selected {len(selected)} ideas for production:")
        for i, idea in enumerate(selected):
            print(f"  {i+1}. {idea['title']} (score: {idea['estimated_viral_score']:.1f})")
        
        return selected
    
    def produce_video(self, idea: Dict) -> Dict:
        """Produce a single video using the explainer pipeline."""
        topic = idea.get("topic", "").replace("how ", "").replace(" ", "_").replace("?", "")
        if not topic:
            topic = idea.get("idea_id", "unknown")
        
        try:
            cmd = [
                sys.executable, "scripts/build_explainer_short.py",
                "--topic", topic,
                "--lang", "en",
                "--blender-samples", str(self.config["production"]["blender_samples"])
            ]
            
            result = subprocess.run(
                cmd, 
                capture_output=True, 
                text=True, 
                cwd=self.project_root, 
                timeout=1800  # 30 min timeout
            )
            
            if result.returncode == 0:
                # Find output video
                video_files = list(self.project_root.glob("final_*.mp4"))
                if video_files:
                    latest = max(video_files, key=lambda f: f.stat().st_mtime)
                    return {
                        "success": True,
                        "video_path": str(latest),
                        "idea": idea,
                        "output": result.stdout
                    }
            
            return {
                "success": False,
                "idea": idea,
                "error": result.stderr
            }
            
        except subprocess.TimeoutExpired:
            return {"success": False, "idea": idea, "error": "Production timeout"}
        except Exception as e:
            return {"success": False, "idea": idea, "error": str(e)}
    
    def upload_to_youtube(self, production_result: Dict) -> Dict:
        """Upload produced video to YouTube."""
        if not production_result.get("success"):
            return {"success": False, "error": "Production failed"}
        
        video_path = production_result["video_path"]
        idea = production_result["idea"]
        
        try:
            cmd = [
                sys.executable, "youtube_uploader.py",
                "--video", video_path,
                "--privacy", self.config["youtube"]["privacy_status"]
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, cwd=self.project_root, timeout=600)
            
            if result.returncode == 0:
                # Extract video ID from output
                for line in result.stdout.split('\n'):
                    if "youtube.com/watch?v=" in line:
                        video_id = line.split("v=")[-1].split()[0]
                        return {
                            "success": True,
                            "video_id": video_id,
                            "url": f"https://youtube.com/watch?v={video_id}",
                            "title": idea.get("title", "")
                        }
            
            return {"success": False, "error": result.stderr}
            
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _generate_summary(self, results: Dict) -> Dict:
        return {
            "total_videos_produced": len([r for r in results["steps"].get("production", {}).get("results", []) if r.get("success")]),
            "total_uploaded": len([r for r in results["steps"].get("upload", {}).get("results", []) if r.get("success")]),
            "niches_processed": results.get("niche", "auto"),
            "pipeline_duration_seconds": 0  # Would calculate from timestamps
        }
    
    def _save_report(self, results: Dict):
        report_path = self.project_root / f"pipeline_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        report_path.write_text(json.dumps(results, indent=2, default=str))
        print(f"\nPipeline report saved to {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Viral Pipeline Orchestrator")
    parser.add_argument("--niche", default="auto", help="Niche to process (auto, biology, space, technology, physics, chemistry)")
    parser.add_argument("--config", help="Config JSON file")
    parser.add_argument("--force", action="store_true", help="Force re-run even if recent")
    parser.add_argument("--step", choices=["crawl", "analyze", "ideas", "produce", "upload", "all"], default="all")
    args = parser.parse_args()
    
    orchestrator = ViralPipelineOrchestrator(Path(args.config) if args.config else None)
    
    if args.step == "all":
        results = orchestrator.run_full_pipeline(args.niche, args.force)
    elif args.step == "crawl":
        results = orchestrator.crawl_trends(args.niche)
    elif args.step == "analyze":
        results = orchestrator.analyze_patterns({})
    elif args.step == "ideas":
        results = orchestrator.generate_ideas({})
    elif args.step == "produce":
        # Would need an idea input
        results = {"error": "Produce step requires idea input"}
    elif args.step == "upload":
        results = {"error": "Upload step requires production result"}
    else:
        results = {"error": f"Unknown step: {args.step}"}
    
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(json.dumps(results.get("summary", results), indent=2))


if __name__ == "__main__":
    main()