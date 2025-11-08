import streamlit as st
import requests
import json
import os
from typing import List, Dict
from dataclasses import dataclass
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Research Paper Summarizer",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(120deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    .paper-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 1.5rem;
        margin: 1rem 0;
        border-left: 4px solid #667eea;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .metric-card {
        background: white;
        border-radius: 8px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .stButton>button {
        background: linear-gradient(120deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.5rem 2rem;
        font-size: 1rem;
        border-radius: 5px;
        transition: transform 0.2s;
    }
    .stButton>button:hover {
        transform: scale(1.05);
    }
</style>
""", unsafe_allow_html=True)

@dataclass
class Paper:
    title: str
    abstract: str
    authors: str
    citations: int
    year: int
    url: str

class ResearchAssistant:
    def __init__(self, semantic_scholar_key: str, openai_key: str):
        self.ss_key = semantic_scholar_key
        self.openai_key = openai_key
        self.base_url = "https://api.semanticscholar.org/graph/v1/paper/search"
        
    def search_papers(self, query: str, limit: int = 10) -> List[Paper]:
        """Search for papers using Semantic Scholar API"""
        headers = {"x-api-key": self.ss_key}
        params = {
            "query": query,
            "limit": limit,
            "fields": "title,abstract,authors,citationCount,year,url"
        }
        
        try:
            response = requests.get(self.base_url, headers=headers, params=params, timeout=30)

            if response.status_code != 200:
                st.error(f"API Error: {response.text}")
                return []
            
            data = response.json()
            papers = []
            
            for p in data.get("data", []):
                papers.append(Paper(
                    title=p.get("title", ""),
                    abstract=p.get("abstract", "No abstract available"),
                    authors=", ".join([a["name"] for a in p.get("authors", [])]),
                    citations=p.get("citationCount", 0),
                    year=p.get("year", "N/A"),
                    url=p.get("url", "#")
                ))
            
            return papers
        except Exception as e:
            st.error(f"Error searching papers: {str(e)}")
            return []
    
    def refine_query_with_llm(self, query: str) -> str:
        """Refine search query using OpenAI API"""
        try:
            response = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.openai_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": "gpt-4o-mini",
                    "messages": [
                        {
                            "role": "user",
                            "content": f"""Refine this research query for academic paper search: '{query}'
                            
                            Return ONLY a JSON object in this exact format:
                            {{"query": "refined_query_here"}}
                            
                            Do not include any explanation or markdown formatting."""
                        }
                    ],
                    "temperature": 0.7
                },
                timeout=30
            )

            # print(f"LLM Response Status: {response.status_code}, Content: {response.json()}")
            
            if response.status_code == 200:
                content = response.json()["choices"][0]["message"]["content"]
                content = content.strip()
                if content.startswith("```json"):
                    content = content[7:-3].strip()
                content = content.replace("'", '"')
                result = json.loads(content)
                return result["query"]
            else:
                return query
        except Exception as e:
            st.warning(f"Could not refine query: {str(e)}")
            return query
    
    def summarize_papers(self, papers: List[Paper]) -> str:
        """Generate summary of papers using OpenAI API"""
        if not papers:
            return "No papers to summarize."
        
        formatted_papers = "\n\n".join([
            f"**Paper {i+1}:**\n"
            f"Title: {p.title}\n"
            f"Authors: {p.authors}\n"
            f"Year: {p.year}\n"
            f"Citations: {p.citations}\n"
            f"Abstract: {p.abstract[:500]}..."
            for i, p in enumerate(papers[:5])
        ])
        
        try:
            response = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.openai_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": "gpt-4o-mini",
                    "messages": [
                        {
                            "role": "user",
                            "content": f"""Provide a comprehensive summary of these research papers:

{formatted_papers}

Structure your summary as:
1. **Overview**: Main themes and topics
2. **Key Findings**: Important discoveries and contributions
3. **Research Trends**: Patterns across papers
4. **Future Directions**: Suggested areas for further research

Use bullet points and be concise."""
                        }
                    ],
                    "temperature": 0.7
                },
                timeout=60
            )
            
            if response.status_code == 200:
                return response.json()["choices"][0]["message"]["content"]
            else:
                return "Could not generate summary."
        except Exception as e:
            return f"Error generating summary: {str(e)}"

def main():
    # Header
    st.markdown('<h1 class="main-header">📚 AI Research Paper Summarizer</h1>', unsafe_allow_html=True)
    st.markdown("### Discover, Analyze, and Summarize Academic Research Papers")
    
    # Sidebar for API keys
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        ss_key = st.text_input(
            "Semantic Scholar API Key",
            type="password",
            help="Get your free API key from semanticscholar.org"
        )
        
        openai_key = st.text_input(
            "OpenAI API Key",
            type="password",
            help="Required for query refinement and summarization"
        )
        
        st.divider()
        
        st.markdown("""
        ### 📖 How to Use
        1. Enter your API keys
        2. Type your research question
        3. Click "Search Papers"
        4. Review results and generate summary
        
        ### 🔑 Get API Keys
        - [Semantic Scholar API](https://www.semanticscholar.org/product/api)
        - [OpenAI API](https://platform.openai.com/api-keys)
        """)
    
    # Main content
    if not ss_key or not openai_key:
        st.info("👈 Please enter your API keys in the sidebar to get started")
        return
    
    # Initialize assistant
    assistant = ResearchAssistant(ss_key, openai_key)
    
    # Search interface
    col1, col2 = st.columns([3, 1])
    
    with col1:
        query = st.text_input(
            "🔍 Enter your research question:",
            placeholder="e.g., What is agentic AI?",
            help="Be specific for better results"
        )
    
    with col2:
        num_papers = st.selectbox("Papers to fetch:", [5, 10, 15, 20], index=1)
    
    # Search button
    if st.button("🚀 Search Papers", use_container_width=True):
        if not query:
            st.warning("Please enter a research question")
            return
        
        with st.spinner("🤖 Refining your query..."):
            refined_query = assistant.refine_query_with_llm(query)
            print(f"Refined Query: {refined_query}")
            
        if refined_query != query:
            st.success(f"✨ Refined query: *{refined_query}*")
        
        with st.spinner("🔎 Searching for papers..."):
            papers = assistant.search_papers(refined_query, num_papers)
        
        if not papers:
            st.error("No papers found. Try a different query.")
            return
        
        # Store in session state
        st.session_state.papers = papers
        st.session_state.query = query
    
    # Display results
    if "papers" in st.session_state and st.session_state.papers:
        papers = st.session_state.papers
        
        # Metrics
        st.divider()
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h3>{len(papers)}</h3>
                <p>Papers Found</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            avg_citations = sum(p.citations for p in papers) / len(papers)
            st.markdown(f"""
            <div class="metric-card">
                <h3>{int(avg_citations)}</h3>
                <p>Avg Citations</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            years = [p.year for p in papers if isinstance(p.year, int)]
            latest_year = max(years) if years else "N/A"
            st.markdown(f"""
            <div class="metric-card">
                <h3>{latest_year}</h3>
                <p>Latest Year</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            total_citations = sum(p.citations for p in papers)
            st.markdown(f"""
            <div class="metric-card">
                <h3>{total_citations}</h3>
                <p>Total Citations</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.divider()
        
        # Generate summary button
        if st.button("📝 Generate AI Summary", use_container_width=True):
            with st.spinner("🤖 Analyzing papers and generating summary..."):
                summary = assistant.summarize_papers(papers)
                st.session_state.summary = summary
        
        # Display summary
        if "summary" in st.session_state:
            st.markdown("## 📊 Research Summary")
            st.markdown(st.session_state.summary)
            st.divider()
        
        # Display papers
        st.markdown("## 📄 Research Papers")
        
        # Sorting options
        sort_by = st.selectbox(
            "Sort by:",
            ["Citations (High to Low)", "Citations (Low to High)", "Year (Recent First)", "Year (Oldest First)"]
        )
        
        if "High to Low" in sort_by:
            papers = sorted(papers, key=lambda p: p.citations, reverse=True)
        elif "Low to High" in sort_by:
            papers = sorted(papers, key=lambda p: p.citations)
        elif "Recent" in sort_by:
            papers = sorted(papers, key=lambda p: p.year if isinstance(p.year, int) else 0, reverse=True)
        else:
            papers = sorted(papers, key=lambda p: p.year if isinstance(p.year, int) else 0)
        
        # Display each paper
        for i, paper in enumerate(papers, 1):
            with st.container():
                title = getattr(paper, "title", None) or "Untitled"
                authors = getattr(paper, "authors", None) or "Unknown"
                year = getattr(paper, "year", None) or "N/A"
                citations = getattr(paper, "citations", None)
                citations = citations if citations is not None else "N/A"
                abstract = getattr(paper, "abstract", None) or "No abstract available."
                url = getattr(paper, "url", None) or "#"
                short_abstract = (abstract[:300] + "...") if len(abstract) > 300 else abstract

                st.markdown(f"""
                <div class="paper-card">
                    <h3>{i}. {title}</h3>
                    <p><strong>Authors:</strong> {authors}</p>
                    <p><strong>Year:</strong> {year} | <strong>Citations:</strong> {citations}</p>
                    <p><strong>Abstract:</strong> {short_abstract}</p>
                    <a href="{url}" target="_blank">🔗 View Full Paper</a>
                </div>
                """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()