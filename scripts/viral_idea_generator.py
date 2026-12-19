"""Viral idea generator - creates new video concepts from viral trends + explainer format."""
import json
import random
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
from viral_trend_crawler import ViralVideo
from viral_pattern_analyzer import ViralPatternAnalyzer


@dataclass
class ViralVideoIdea:
    """A generated video idea optimized for virality."""
    idea_id: str
    title: str
    niche: str
    topic: str
    viral_hooks: List[str]
    topic_cluster: str
    format_style: str
    target_audience: str
    estimated_viral_score: float
    fact_pack_requirements: List[str]
    episode_structure: Dict[str, Any]
    viral_elements: Dict[str, Any]
    trending_source_videos: List[str]
    created_at: str
    priority: int


class ViralIdeaGenerator:
    """Generates viral video ideas by combining trending patterns with explainer format."""
    
    # Viral title templates optimized for Shorts
    TITLE_TEMPLATES = [
        "How {topic} Actually Works (3D Animation)",
        "Why {topic} Is {adjective} (Explained in 60s)",
        "What Happens When You {action}? (3D Breakdown)",
        "{number} Things You Didn't Know About {topic}",
        "The Truth About {topic} (They Don't Tell You)",
        "Why {common_belief} About {topic} Is Wrong",
        "What {expert_type} Discovered About {topic}",
        "This Is What {topic} Looks Like Inside (3D)",
        "Stop {common_mistake} With {topic} (Do This Instead)",
        "{topic} vs {alternative}: What's Actually Better?",
    ]
    
    # Adjective bank for viral titles
    ADJECTIVES = [
        "Mind-Blowing", "Shocking", "Unbelievable", "Insane", "Crazy",
        "Game-Changing", "Life-Changing", "Hidden", "Secret", "Forgotten",
        "Counter-Intuitive", "Surprising", "Revolutionary", "Game-Changing"
    ]
    
    # Topic templates by niche
    NICHE_TOPICS = {
        "biology": [
            ("how inhalers deliver medicine", "metered-dose inhaler mechanism"),
            ("how vaccines train immune system", "mRNA vaccine mechanism"),
            ("how neurons transmit signals", "action potential propagation"),
            ("how CRISPR edits genes", "CRISPR-Cas9 mechanism"),
            ("how antibiotics kill bacteria", "antibiotic resistance mechanism"),
            ("how your heart pumps blood", "cardiac cycle"),
            ("how DNA replicates", "DNA replication fork"),
            ("how muscles contract", "sliding filament theory"),
            ("how kidneys filter blood", "nephron function"),
            ("how eyes convert light to vision", "phototransduction"),
        ],
        "space": [
            ("why Earth has seasons", "axial tilt and orbit"),
            ("how black holes form", "stellar collapse"),
            ("why Mars lost its atmosphere", "solar wind stripping"),
            ("how rockets escape gravity", "orbital mechanics"),
            ("why the Moon causes tides", "gravitational forces"),
            ("how we detect exoplanets", "transit method"),
            ("what happens inside a black hole", "event horizon physics"),
            ("why Venus spins backwards", "planetary formation"),
            ("how the ISS stays in orbit", "orbital velocity"),
            ("what happens when stars die", "stellar evolution"),
        ],
        "technology": [
            ("how SSDs store data", "NAND flash memory"),
            ("how 5G works", "millimeter wave technology"),
            ("how GPUs render graphics", "parallel processing"),
            ("how blockchain works", "distributed consensus"),
            ("how AI learns", "neural network backpropagation"),
            ("how quantum computers work", "qubit superposition"),
            ("how lithium batteries work", "ion intercalation"),
            ("how fiber optics transmit data", "total internal reflection"),
            ("how touchscreens detect touch", "capacitive sensing"),
            ("how compression algorithms work", "data encoding"),
        ],
        "physics": [
            ("how magnets work", "magnetic domains"),
            ("how lasers work", "stimulated emission"),
            ("how nuclear fusion works", "plasma confinement"),
            ("how superconductors work", "Cooper pairs"),
            ("how particle accelerators work", "RF cavities"),
            ("how semiconductors work", "band gap theory"),
            ("how fiber optics work", "total internal reflection"),
            ("how NMR/MRI works", "nuclear magnetic resonance"),
            ("how thermoelectrics work", "Seebeck effect"),
            ("how piezoelectricity works", "crystal lattice stress"),
        ],
        "chemistry": [
            ("how catalysts work", "activation energy reduction"),
            ("how batteries store energy", "redox reactions"),
            ("how soap cleans", "micelle formation"),
            ("how fire works", "combustion chain reaction"),
            ("how polymers form", "polymerization mechanisms"),
            ("how indicators change color", "pH-sensitive chromophores"),
            ("how electroplating works", "electrochemical deposition"),
            ("how fuel cells work", "electrochemical conversion"),
            ("how photochromic lenses work", "molecular rearrangement"),
            ("how glow sticks work", "chemiluminescence"),
        ],
    }
    
    # Action verbs for dynamic titles
    ACTIONS = [
        ("breathe in", "inhale"),
        ("touch", "contact"),
        ("heat up", "thermal excitation"),
        ("cool down", "thermal relaxation"),
        ("apply pressure", "mechanical stress"),
        ("shine light on", "photoexcitation"),
        ("pass current through", "electrical conduction"),
        ("mix", "chemical reaction"),
        ("freeze", "phase transition"),
        ("stretch", "elastic deformation"),
    ]
    
    def __init__(self, analyzer: ViralPatternAnalyzer = None):
        self.analyzer = analyzer
        self.report = analyzer.analyze_all() if analyzer else {}
    
    def generate_ideas(self, niche: str, count: int = 10) -> List[Dict[str, Any]]:
        """Generate viral video ideas for a niche."""
        if niche.lower() not in self.NICHE_TOPICS:
            raise ValueError(f"Unknown niche: {niche}")
        
        topics = self.NICHE_TOPICS[niche.lower()]
        ideas = []
        
        for i, (topic_desc, topic_mechanism) in enumerate(topics[:count]):
            idea = self._generate_single_idea(niche, topic_desc, topic_mechanism, i)
            ideas.append(asdict(idea))
        
        return ideas
    
    def _generate_single_idea(self, niche: str, topic_desc: str, topic_mechanism: str, index: int) -> dict:
        """Generate a single viral video idea."""
        # Pick viral elements from analysis
        hooks = self._select_viral_hooks()
        cluster = self._select_topic_cluster()
        format_style = self._select_format()
        
        # Generate title using viral templates
        title = self._generate_viral_title(topic_desc, topic_mechanism)
        
        # Build viral elements
        viral_elements = {
            "title_hooks": hooks,
            "topic_cluster": cluster,
            "format_style": "3d_animation",
            "visual_style": "clean_minimal_3d",
            "color_palette": self._get_niche_palette(niche),
            "pacing": "fast_hook_then_explain",
            "hook_timestamp": "0-3s",
            "retention_hooks": ["3s", "15s", "30s", "45s"],
            "cta": "subscribe_for_more_science",
            "hashtags": self._generate_hashtags(niche),
        }
        
        # Episode structure for 3D explainer
        episode_structure = self._build_episode_structure(niche, topic_desc)
        
        # Fact pack requirements
        fact_requirements = self._get_fact_requirements(niche, topic_desc)
        
        # Trending source videos
        source_videos = self._get_trending_sources(niche)
        
        idea_id = f"{niche}_{topic_desc.replace(' ', '_').replace('how_', '').replace(' ', '_')}_{datetime.now().strftime('%Y%m%d')}"
        
        return ViralVideoIdea(
            idea_id=idea_id,
            title=viral_elements["title"],
            niche=niche,
            topic=topic_desc,
            viral_hooks=viral_elements["title_hooks"],
            topic_cluster=viral_elements["topic_cluster"],
            format_style=viral_elements["format_style"],
            target_audience="curious_learners_18-35",
            estimated_viral_score=self._estimate_viral_score(viral_elements),
            fact_pack_requirements=fact_requirements,
            episode_structure=episode_structure,
            viral_elements=viral_elements,
            trending_source_videos=source_videos,
            created_at=datetime.now().isoformat(),
            priority=len(self._get_niche_palette(niche)) + len(hooks)  # Simple priority
        )
    
    def _select_viral_hooks(self) -> List[str]:
        """Select viral hooks from analysis."""
        if self.report and "title_hooks" in self.report:
            top_hooks = [p.pattern for p in self.report["title_hooks"][:3]]
            if top_hooks:
                return top_hooks
        return ["how_to", "why_question", "numbered_list"]
    
    def _select_topic_cluster(self) -> str:
        if self.report and "topic_clusters" in self.report:
            return self.report["topic_clusters"][0].pattern if self.report["topic_clusters"] else "mind_blowing"
        return "mind_blowing"
    
    def _select_format(self) -> str:
        if self.report and "formats" in self.report:
            return self.report["formats"][0].pattern if self.report["formats"] else "animation_3d"
        return "animation_3d"
    
    def _generate_viral_title(self, topic_desc: str, mechanism: str) -> str:
        """Generate a viral-optimized title."""
        templates = [
            f"How {topic_desc.title()} Actually Works (3D Animation)",
            f"Why {topic_desc.title()} Is {'Mind-Blowing' if random.random() > 0.5 else 'Counter-Intuitive'} (Explained)",
            f"What Happens Inside {topic_desc.title()}? (3D Breakdown)",
            f"3 Things You Didn't Know About {topic_desc.title()}",
            f"The Truth About {topic_desc.title()} (They Don't Tell You)",
            f"Why Everything You Know About {topic_desc.title()} Is Wrong",
            f"This Is What {topic_desc.title()} Looks Like Inside (3D)",
        ]
        return random.choice(templates)
    
    def _get_niche_palette(self, niche: str) -> Dict[str, str]:
        palettes = {
            "biology": {"primary": "#E91E63", "secondary": "#FCE4EC", "accent": "#4CAF50", "bg": "#1A1A2E"},
            "space": {"primary": "#673AB7", "secondary": "#EDE7F6", "accent": "#FFD700", "bg": "#0D0D1A"},
            "technology": {"primary": "#2196F3", "secondary": "#E3F2FD", "accent": "#00BCD4", "bg": "#0A1929"},
            "physics": {"primary": "#FF5722", "secondary": "#FFF3E0", "accent": "#FFEB3B", "bg": "#1B0A0A"},
            "chemistry": {"primary": "#9C27B0", "secondary": "#F3E5F5", "accent": "#00E676", "bg": "#1A0A1F"},
        }
        return palettes.get(niche, palettes["biology"])
    
    def _build_episode_structure(self, niche: str, topic_desc: str) -> Dict[str, Any]:
        """Build episode structure for 3D explainer."""
        base_structure = {
            "aspect": [9, 16],
            "fps": 30,
            "target_duration": 45,
            "beats": [
                {"id": "hook", "duration": 3, "action": "wide_reveal", "purpose": "visual_hook"},
                {"id": "context", "duration": 5, "action": "show_full_object", "purpose": "establish_context"},
                {"id": "explode", "duration": 4, "action": "explode_components", "purpose": "show_parts"},
                {"id": "mechanism_1", "duration": 6, "action": "cutaway_mechanism", "purpose": "explain_core"},
                {"id": "mechanism_2", "duration": 6, "action": "particle_flow", "purpose": "show_process"},
                {"id": "application", "duration": 5, "action": "real_world_use", "purpose": "relevance"},
                {"id": "summary", "duration": 4, "action": "reassemble_zoom_out", "purpose": "synthesis"},
                {"id": "outro", "duration": 3, "action": "logo_cta", "purpose": "retention"},
            ]
        }
        return base_structure
    
    def _get_fact_requirements(self, niche: str, topic_desc: str) -> List[str]:
        """Get fact pack requirements for this topic."""
        base = [
            f"Primary mechanism: {topic_desc}",
            "Step-by-step process with timestamps",
            "Key components with scientific names",
            "Common misconceptions to address",
            "Safety/medical disclaimer if applicable",
        ]
        return base
    
    def _get_trending_sources(self, niche: str) -> List[str]:
        return []  # Would be populated from crawler
    
    def _estimate_viral_score(self, viral_elements: Dict) -> float:
        """Estimate viral score based on selected elements."""
        base = 50
        hook_bonus = len(viral_elements.get("title_hooks", [])) * 5
        cluster_bonus = 10 if viral_elements.get("topic_cluster") in ["mind_blowing", "counter_intuitive"] else 5
        format_bonus = 10 if viral_elements.get("format_style") == "animation_3d" else 5
        return min(base + hook_bonus + cluster_bonus + format_bonus, 100)
    
    def save_ideas(self, ideas: List[Dict], output_path: Path):
        """Save generated ideas to JSON."""
        data = {
            "generated_at": datetime.now().isoformat(),
            "count": len(ideas),
            "ideas": ideas
        }
        output_path.write_text(json.dumps(data, indent=2))
        print(f"Saved {len(ideas)} viral ideas to {output_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Viral Idea Generator")
    parser.add_argument("--niche", required=True, choices=["biology", "space", "technology", "physics", "chemistry", "all"])
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--analysis-input", help="Input analysis report from viral_pattern_analyzer")
    parser.add_argument("--output", help="Output ideas JSON file")
    args = parser.parse_args()
    
    analyzer = None
    if args.analysis_input:
        report = json.loads(Path(args.analysis_input).read_text())
        analyzer = ViralPatternAnalyzer([])
        analyzer.report = report
    
    generator = ViralIdeaGenerator(analyzer)
    
    niches = [args.niche] if args.niche != "all" else ["biology", "space", "technology", "physics", "chemistry"]
    
    all_ideas = []
    for niche in niches:
        ideas = generator.generate_ideas(niche, args.count)
        all_ideas.extend(ideas)
        print(f"Generated {len(ideas)} ideas for {niche}")
    
    if args.output:
        output_data = {
            "generated_at": datetime.now().isoformat(),
            "total": len(all_ideas),
            "ideas": all_ideas
        }
        Path(args.output).write_text(json.dumps(output_data, indent=2))
        print(f"Saved {len(all_ideas)} ideas to {args.output}")
    else:
        for idea in all_ideas[:5]:
            print(f"- {idea['title']} (score: {idea['estimated_viral_score']:.1f})")


if __name__ == "__main__":
    main()