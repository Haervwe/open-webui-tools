"""
title: arXiv Research MCTS Pipe
description: Funtion Pipe made to create summary of searches uning arXiv.org for relevant papers on a topic and web scrape for more contextual information in a MCTS fashion.
author: Haervwe
author_url: https://github.com/Haervwe/open-webui-tools/
funding_url: https://github.com/Haervwe/open-webui-tools
original MCTS implementation i based this project of: https://github.com/av // https://openwebui.com/f/everlier/mcts/
git: https://github.com/Haervwe/open-webui-tools
version: 0.5.2
required_open_webui_version: 0.9.1
"""

from datetime import datetime 
import logging
import random
import re
import math
import json
import os
import aiohttp
from typing import List, Dict, AsyncGenerator, Callable, Awaitable, Literal
from pydantic import BaseModel, Field
from open_webui.constants import TASKS

from open_webui.main import generate_chat_completions
from open_webui.models.users import User, Users


name = "Research Pipe"


def setup_logger():
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.DEBUG)
        handler = logging.StreamHandler()
        handler.set_name(name)
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False
    return logger


logger = setup_logger()


# Node class for MCTS
class Node:
    def __init__(self, **kwargs):
        self.id = "".join(random.choices("abcdefghijklmnopqrstuvwxyz", k=4))
        self.content = kwargs.get("content")
        self.parent = kwargs.get("parent")
        self.research = kwargs.get("research", [])
        self.exploration_weight = kwargs.get("exploration_weight", 1.414)
        self.max_children = kwargs.get("max_children", 3)
        self.children = []
        self.visits = 0
        self.value = 0
        self.score = 0
        self.temperature = kwargs.get("temperature", 1)
        self.depth = kwargs.get("depth", 1)

    def add_child(self, child: "Node"):
        child.parent = self
        self.children.append(child)
        return child

    def fully_expanded(self):
        return len(self.children) >= self.max_children

    def uct_value(self):
        epsilon = 1e-6
        if not self.parent:
            return float("inf")
        return self.value / (
            self.visits + epsilon
        ) + self.exploration_weight * math.sqrt(
            math.log(self.parent.visits) / (self.visits + epsilon)
        )

    def mermaid(self, offset=0, selected=None):
        padding = " " * offset

        # Sanitize content for Mermaid compatibility
        def sanitize_content(text):
            if not text:
                return "root"
            # Remove problematic characters and limit length
            sanitized = text[:25].replace("\n", " ")
            # Replace special characters that could break Mermaid syntax
            sanitized = re.sub(r'[(){}<>:"[\]]', "", sanitized)
            # Replace multiple spaces with single space
            sanitized = re.sub(r"\s+", " ", sanitized)
            # Ensure the text is not empty after sanitization
            return sanitized.strip() or "node"

        # Create node content
        content_preview = sanitize_content(self.content)

        # Create node ID and label
        node_label = f"{self.id}:{self.visits} - {content_preview}"
        # Escape any remaining special characters in the label
        node_label = node_label.replace('"', "&quot;")

        # Generate node definition
        msg = f'{padding}{self.id}["{node_label}"]\n'

        # Add styling if node is selected
        if selected == self.id:
            msg += f"{padding}style {self.id} stroke:#0ff,stroke-width:4px\n"

        # Generate children connections
        for child in self.children:
            msg += child.mermaid(offset + 4, selected)
            msg += f"{padding}{self.id} --> {child.id}\n"

        return msg


class MCTS:
    def __init__(self, **kwargs):
        self.topic = kwargs.get("topic")
        self.root = kwargs.get("root")
        self.pipe = kwargs.get("pipe")
        self.selected = None
        self.max_depth = kwargs.get("max_depth", 3)
        self.breadth = kwargs.get("breadth", 2)


    async def select(self):
        node = self.root
        while node.children:
            node = max(node.children, key=lambda child: child.uct_value())
        return node

    async def expand(self, node: Node, depth):
        await self.pipe.progress(f"Exploring research paths from {node.id}...")
        await self.pipe.emit_replace(self.mermaid(node))
        temperature = self.define_temperature(
            depth,
            node.score,
            self.max_depth,
            self.pipe.valves.TEMPERATURE_MAX,
            self.pipe.valves.TEMPERATURE_MIN,
            self.pipe.valves.DINAMYC_TEMPERATURE_DECAY,
        )
        for i in range(self.breadth):
            await self.pipe.emit_replace(self.mermaid(node))
            improvement = await self.pipe.get_improvement(node.content, self.topic)
            await self.pipe.emit_message(
                f"\nResearch direction {i+1}: {improvement}\n\n"
            )
            logger.debug(f"temperature:{temperature}")
            research = await self.pipe.gather_research(
                f"""Generate a new arXiv search query based on the improvement suggestion:
            Topic: {self.topic}
            Improvement: {improvement}"""
            )

            synthesis = await self.pipe.synthesize_research(
                research, self.topic, temperature
            )

            child = Node(
                content=synthesis,
                research=research,
                max_children=self.breadth,
                temperature=temperature,
            )
            node.add_child(child)

            await self.pipe.emit_replace(self.mermaid(node))

        return random.choice(node.children)

    def define_temperature(
        self,
        current_depth: int,
        parent_score: float,
        max_depth: int,
        temperature_max: float,
        temperature_min: float,
        dynamic: bool,
    ):
        if not self.pipe.valves.TEMPERATURE_DECAY:
            return 1

        if dynamic and parent_score > 0:
            # Inversely proportional to parent_score (higher temperature (creativity) for lower scores)
            score_normalized = parent_score / 10.0  # Normalize to 0-1 range
            scaling_factor = 1.0 + (1.0 - score_normalized) * (
                temperature_max - temperature_min
            )  # Scales with difference from ideal score
            temperature = (
                ((temperature_max - temperature_min) * (current_depth / max_depth))
                + temperature_min
            ) * scaling_factor
            # Clamp within bounds
            temperature_clamped = max(
                temperature_min, min(temperature, temperature_max)
            )

            return temperature_clamped

        else:  # Standard decay, not influenced by parent score
            temperature = temperature_max - (temperature_max - temperature_min) * (
                current_depth / max_depth
            )
            return temperature

    async def simulate(self, node):
        await self.pipe.progress(f"Evaluating research path {node.id}...")
        return await self.pipe.evaluate_content(node.content, self.topic)

    def backpropagate(self, node, score):
        while node:
            node.visits += 1
            node.value += score
            node.score = score
            node = node.parent

    def mermaid(self, selected=None):
        return f"""
```mermaid
graph LR
{self.root.mermaid(0, selected.id if selected else None)}
```
"""

    def best_child(self):
        return max(self.root.children, key=lambda child: child.visits)


EventEmitter = Callable[[dict], Awaitable[None]]


class Pipe:
    __current_event_emitter__: EventEmitter
    __current_node__: Node
    __question__: str
    __model__: str

    class Valves(BaseModel):
        MODEL: str = Field(
            default=None, description="Model to use (model id from ollama)"
        )
        KEENABLE_API_KEY: str = Field(
            default="", description="API key for Keenable search service. When empty, KEENABLE_API_KEY from the environment is used only if no Tavily key is configured.",
            json_schema_extra={"input": {"type": "password"}},
        )
        WEB_SEARCH_PROVIDER: Literal["auto", "keenable", "tavily"] = Field(
            default="auto", description="Web search provider. auto uses the configured Keenable key, then the configured Tavily key, then the KEENABLE_API_KEY environment variable.",
        )
        TAVILY_API_KEY: str = Field(
            default="", description="API key for Tavily search service",
            json_schema_extra={"input": {"type": "password"}},
        )
        MAX_SEARCH_RESULTS: int = Field(
            default=3, description="Maximum number of search results to fetch per query"
        )
        ARXIV_MAX_RESULTS: int = Field(
            default=3, description="Maximum number of arXiv papers to fetch"
        )
        TREE_DEPTH: int = Field(
            default=4, description="Maximum depth of the research tree"
        )
        TREE_BREADTH: int = Field(
            default=3, description="Number of research paths to explore at each node"
        )
        EXPLORATION_WEIGHT: float = Field(
            default=1.414, description="Controls exploration vs exploitation"
        )
        TEMPERATURE_DECAY: bool = Field(
            default=True,
            description="Activates Temperature , lowers the Temperature in each subsequent step",
        )
        DINAMYC_TEMPERATURE_DECAY: bool = Field(
            default=True,
            description="Activates Temperature  Dynamic mapping, giving higher creativity for lower scored parent nodes",
        )
        TEMPERATURE_MAX: float = Field(
            default=1.4,
            description="Temperature for starting the MCTS process with Temperature decay ONLY if active",
        )
        TEMPERATURE_MIN: float = Field(
            default=0.5,
            description="Temperature the MCTS process will attempt to converge to with Temperature decay, if set to dinamic this value is not fixed",
        )

    def __init__(self):
        self.valves = self.Valves()

    def pipes(self) -> list[dict[str, str]]:

        out = [{"id": f"{name}-{self.valves.MODEL}", "name": f"{name}"}]
        return out

    def resolve_model(self, body: dict) -> str:
        model_id = body.get("model")
        without_pipe = ".".join(model_id.split(".")[1:])
        return without_pipe.replace(f"{name}-", "")

    @property
    def current_date(self) -> str:

        return datetime.now().strftime("%Y-%m-%d")
    
    def resolve_question(self, body: dict) -> str:
        return body.get("messages")[-1].get("content").strip()

    async def search_arxiv(self, query: str) -> List[Dict]:
        """Robust arXiv search using searchthearxiv.com with fallback and improved parsing."""
        await self.emit_status("tool", f"Fetching arXiv papers for: {query}...", False)
        try:
            base_url = "https://searchthearxiv.com/search"
            params = {"query": query}
            headers = {
                "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/132.0.0.0 Safari/537.36",
                "x-requested-with": "XMLHttpRequest",
            }
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    base_url, params=params, headers=headers, timeout=30
                ) as response:
                    response.raise_for_status()
                    root = await response.json(content_type=None)

            entries = root.get("papers", [])
            if not entries:
                await self.emit_status(
                    "tool", f"No papers found on arXiv related to '{query}'", True
                )
                return []

            results = []
            for entry in entries[: self.valves.ARXIV_MAX_RESULTS]:
                title = entry.get("title", "Unknown Title").strip()
                authors = entry.get("authors", "Unknown Authors")
                summary = entry.get("abstract", "No summary available").strip()
                arxiv_id = entry.get("id")
                url = (
                    f"https://arxiv.org/abs/{arxiv_id}"
                    if arxiv_id
                    else "No link available"
                )
                pdf_url = (
                    f"https://arxiv.org/pdf/{arxiv_id}"
                    if arxiv_id
                    else "No link available"
                )
                year = entry.get("year")
                month = entry.get("month")
                pub_date = f"{month}-{int(year)}" if year and month else "Unknown Date"

                results.append(
                    {
                        "title": title,
                        "authors": authors,
                        "summary": summary,
                        "url": url,
                        "pdf_url": pdf_url,
                        "pub_date": pub_date,
                        "content": summary,  # for compatibility with synthesis
                    }
                )

            await self.emit_status("tool", f"arXiv papers found: {len(results)}", True)
            return results

        except aiohttp.ClientError as e:
            error_msg = f"Error searching arXiv: {str(e)}"
            await self.emit_status("tool", error_msg, True)
            return []
        except Exception as e:
            error_msg = f"Unexpected error during arXiv search: {str(e)}"
            await self.emit_status("tool", error_msg, True)
            return []

    async def _keenable_search(self, query: str, api_key: str) -> List[Dict]:
        """Search the web using the keyed Keenable API."""
        if not api_key:
            return []
        try:
            count = max(1, int(self.valves.MAX_SEARCH_RESULTS))
            data = {
                "query": query,
                "max_results": count,
                "mode": "realtime",
                "snippet_max_length": min(10000, max(180, 6000 // count)),
                "disable_cards": True,
            }
            headers = {"Content-Type": "application/json", "X-API-Key": api_key}
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
                async with session.post("https://api.keenable.ai/v1/search", headers=headers, json=data, allow_redirects=False) as response:
                    if not 200 <= response.status < 300:
                        logger.error(f"Keenable API error: {response.status}")
                        return []
                    result = await response.json()
                    if not isinstance(result, dict) or not isinstance(result.get("results"), list):
                        logger.error("Keenable API response has no results array")
                        return []
                    output = []
                    for index, item in enumerate(result["results"]):
                        if not isinstance(item, dict) or not isinstance(item.get("url"), str) or not item["url"]:
                            continue
                        output.append({
                            "title": item.get("title") if isinstance(item.get("title"), str) else item["url"],
                            "url": item["url"],
                            "content": item.get("snippet") if isinstance(item.get("snippet"), str) else "",
                        })
                    return output
        except Exception as e:
            logger.error(f"Keenable search error: {e}")
            return []

    async def search_web(self, query: str) -> List[Dict]:
        """Search the web using Keenable or Tavily."""
        provider = self.valves.WEB_SEARCH_PROVIDER
        keenable_key = self.valves.KEENABLE_API_KEY.strip()
        if provider == "keenable":
            return await self._keenable_search(
                query, keenable_key or os.getenv("KEENABLE_API_KEY", "").strip()
            )
        if provider == "auto":
            if keenable_key:
                return await self._keenable_search(query, keenable_key)
            if not self.valves.TAVILY_API_KEY:
                env_key = os.getenv("KEENABLE_API_KEY", "").strip()
                if env_key:
                    return await self._keenable_search(query, env_key)

        if not self.valves.TAVILY_API_KEY:
            return []

        async with aiohttp.ClientSession() as session:
            try:
                url = "https://api.tavily.com/search"
                headers = {"Content-Type": "application/json"}
                data = {
                    "api_key": self.valves.TAVILY_API_KEY,
                    "query": query,
                    "max_results": self.valves.MAX_SEARCH_RESULTS,
                    "search_depth": "advanced",
                }
                async with session.post(url, headers=headers, json=data) as response:
                    logger.debug(f"Tavily API response status: {response.status}")
                    if response.status == 200:
                        result = await response.json()
                        results = result.get("results", [])
                        return [
                            {
                                "title": result["title"],
                                "url": result["url"],
                                "content": result["content"],
                                "score": result["score"],
                            }
                            for result in results
                        ]
                    else:
                        logger.error(f"Tavily API error: {response.status}")
                        return []
            except Exception as e:
                logger.error(f"Search error: {e}")
                return []

    async def gather_research(self, topic: str) -> List[Dict]:
        """Gather initial research for the given topic"""
        await self.emit_status("tool", f"Researching...", False)

        # Preprocess the initial user query
        web_query, arxiv_query = await self.preprocess_query(topic)

        # Perform web search and arXiv search using the preprocessed queries
        web_research = await self.search_web(web_query)
        await self.emit_status(
            "tool", f"Web sources found:: {len(web_research)}", False
        )
        arxiv_research = await self.search_arxiv(arxiv_query)

        await self.emit_status(
            "tool", f"ArXiv papers found:: {len(arxiv_research)}", False
        )
        research = web_research + arxiv_research
        logger.debug(
            f"Research Result Created : ArXiv papers found: {len(arxiv_research)}, Web sources found: {len(web_research)}"
        )
        await self.emit_status(
            "user",
            f"Research gathered: ArXiv papers found: {len(arxiv_research)}, Web sources found: {len(web_research)}",
            True,
        )
        return research

    async def preprocess_query(self, query: str) -> tuple[str, str]:
        """Preprocess and enhance the initial user query for optimized web and arXiv searches."""

        # Prompt for web search query enhancement
        prompt_web = f"""
        Enhance the following query to improve the relevance of web search results:
        - Focus on adding relevant keywords, synonyms, or contextual phrases
        - The input query may be an initial vague request or an essay with proposed improvements
        - Only output the enhanced query, ready for an API call, without explanations or titles

        Current date: {self.current_date}
        
        Initial query: "{query}"
        
        Enhanced web search query:
        """
        web_query = await self.get_completion(prompt_web)

        # NEW: Simpler, high-recall arXiv prompt
        prompt_arxiv = f"""
        Given the following research topic, generate a concise arXiv search query that maximizes the chance of finding relevant papers.
        - Prefer a short list of keywords or phrases.
        - Avoid using too many AND/OR/NOT connectors.
        - Use fields like ti: (title), abs: (abstract), or cat: (category) only if clearly relevant.
        - If unsure, just use the main topic as a keyword.

        Topic: "{query}"

        Output ONLY the arXiv search query, no explanations or formatting.
        
        Current date: {self.current_date}
        """
        arxiv_query = await self.get_completion(prompt_arxiv)

        return web_query, arxiv_query

    async def get_streaming_completion(
        self,
        messages,
        temperature: float = 1,
    ) -> AsyncGenerator[str, None]:
        try:
            form_data = {
                "model": self.__model__,
                "messages": messages,
                "stream": True,
                "temperature": temperature,
            }
            response = await generate_chat_completions(
                self.__request__,
                form_data,
                user=self.__user__,
            )

            # Ensure the response has body_iterator
            if not hasattr(response, "body_iterator"):
                raise ValueError("Response does not support streaming")

            async for chunk in response.body_iterator:
                # Use the updated chunk content method
                for part in self.get_chunk_content(chunk):
                    yield part

        except Exception as e:
            raise RuntimeError(f"Streaming completion failed: {e}")

    @staticmethod
    def get_response_content(response) -> str:
        """OWUI >= 0.12 returns upstream errors as a Response object (not a dict)."""
        if not isinstance(response, dict):
            body = getattr(response, "body", b"") or b""
            if isinstance(body, bytes):
                body = body.decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Completion failed ({getattr(response, 'status_code', 'unknown')}): {str(body)[:500]}"
            )
        if response.get("error"):
            raise RuntimeError(f"Completion failed: {response['error']}")
        choices = response.get("choices") or [{}]
        return (choices[0].get("message") or {}).get("content") or ""

    async def get_completion(self, messages) -> str:
        response = await generate_chat_completions(
            self.__request__,
            {
                "model": self.__model__,
                "messages": [{"role": "user", "content": messages}],
                "stream": False,
            },
            user=self.__user__,
        )
        return self.get_response_content(response)

    async def get_improvement(self, content: str, topic: str) -> str:
        """Get improvement suggestion"""
        prompt = f"""
    How can this research synthesis be improved?
    Topic: {topic}

    Current synthesis:
    {content}

    Suggest ONE specific improvement in a single sentence.
    """
        return await self.get_completion(prompt)

    async def synthesize_research(
        self, research: List[Dict], topic: str, temperature
    ) -> str:
        """Synthesize research content with streaming"""
        research_text = "\n\n".join(
            f"Title: {r['title']}\nContent: {r['content']}\nURL: {r['url']}"
            for r in research
        )

        prompt = f"""
    Create a research synthesis on the topic: {topic}

    Available research:
    {research_text}

    Create a comprehensive synthesis that:
    1. Integrates the sources
    2. Highlights key findings
    3. Maintains academic rigor while being accessible
    
    Current date: {self.current_date}
    """
        complete = ""
        async for chunk in self.get_streaming_completion(
            [{"role": "user", "content": prompt}], temperature
        ):
            complete += chunk
            await self.emit_message(chunk)
        return complete

    async def evaluate_content(self, content: str, topic: str) -> float:
        """Evaluate research content quality based on topic and content."""
        logger.debug(f"Evaluating content for topic: {topic[:50]}...")
        # Improved and detailed prompt
        prompt = f"""
        Evaluate the quality of the research synthesis provided below:

        Content: "{content}"
        Topic: "{topic}"

        Consider the following criteria:
        1. Integration of sources.
        2. Depth of analysis.
        3. Clarity and coherence.
        4. Relevance to the topic.

        Provide a single numeric score between 1 and 10, inclusive. 
        Do not include any explanation or additional text in your response—just the number.
        """
        score = 0.0
        try:
            result = await self.get_completion(prompt)
            match = re.search(r"\b(10|\d(\.\d+)?)\b", result.strip())
            if match:
                score = float(match.group())
                if 1.0 <= score <= 10.0:
                    return score
                else:
                    logger.debug(f"Score out of range: {score}. Result was: {result}")
                    return 0.0
            else:
                logger.debug(f"No valid number in response: {result}")
                return score
        except Exception as e:

            logger.debug(f"Error during evaluation: {e}")
            return score

    def get_chunk_content(self, chunk):
        # Parse chunk into a string
        if isinstance(chunk, str):  # Handle case if chunk is already a string
            chunk_str = chunk
        elif isinstance(chunk, bytes):  # If chunk is binary, assume it's utf-8
            chunk_str = chunk.decode("utf-8")
        else:
            logger.debug(
                f"Expected type of chunk to be either string or bytes, found: {type(chunk)}"
            )
            chunk_str = chunk

        if chunk_str.startswith("data: "):
            chunk_str = chunk_str[6:]

        chunk_str = chunk_str.strip()

        if chunk_str == "[DONE]" or not chunk_str:
            return

        try:
            chunk_data = json.loads(chunk_str)
            if "choices" in chunk_data and len(chunk_data["choices"]) > 0:
                delta = chunk_data["choices"][0].get("delta", {})
                if "content" in delta:
                    yield delta["content"]
        except json.JSONDecodeError:
            logger.error(f'ChunkDecodeError: unable to parse "{chunk_str[:100]}"')

    async def get_message_completion(self, model: str, content):
        async for chunk in self.get_streaming_completion(
            [{"role": "user", "content": content}]
        ):
            yield chunk

    async def stream_prompt_completion(self, prompt, **format_args):
        complete = ""
        async for chunk in self.get_message_completion(
            self.__model__,
            prompt.format(**format_args),
        ):
            complete += chunk
            await self.emit_message(chunk)
        return complete

    async def pipe(
        self,
        body: dict,
        __user__: dict,
        __event_emitter__=None,
        __task__=None,
        __model__=None,
        __request__=None,
    ) -> str:
        model = self.valves.MODEL
        logger.debug(f"Model {model}")
        logger.debug(f"User: {__user__}")
        self.__user__ = await Users.get_user_by_id(__user__["id"])
        self.__request__ = __request__
        if __task__ and __task__ != TASKS.DEFAULT:
            logger.debug(f"Model {TASKS}")
            response = await generate_chat_completions(
                self.__request__,
                {"model": model, "messages": body.get("messages"), "stream": False},
                user=self.__user__,
            )
            content = self.get_response_content(response)
            return f"{name}: {content}"
        logger.debug(f"Pipe {name} received: {body}"[:70])
        self.__current_event_emitter__ = __event_emitter__
        self.__model__ = model  # Assign after title check

        topic = body.get("messages", [])[-1].get("content", "").strip()

        await self.progress("Initializing research process...")
        initial_temperature = (
            self.valves.TEMPERATURE_MAX if self.valves.TEMPERATURE_DECAY else 1
        )
        # Initial research
        initial_research = await self.gather_research(topic)
        initial_content = await self.synthesize_research(
            initial_research, topic, initial_temperature
        )

        root = Node(
            content=initial_content,
            research=initial_research,
            max_children=self.valves.TREE_BREADTH,
        )

        mcts = MCTS(
            root=root,
            pipe=self,
            topic=topic,
            max_depth=self.valves.TREE_DEPTH,
            breadth=self.valves.TREE_BREADTH,
        )

        best_content = initial_content
        best_score = -float("inf")
        best_child = None
        for i in range(self.valves.TREE_DEPTH):
            await self.progress(f"Research iteration {i+1}/{self.valves.TREE_DEPTH}...")

            leaf = await mcts.select()
            child = await mcts.expand(leaf, i + 1)
            score = await mcts.simulate(child)
            mcts.backpropagate(child, score)

            if score > best_score:
                best_score = score
                best_content = child.content
                best_child = child
        await self.done()
        # Returned (not emitted) so OWUI >= 0.12 keeps it as the final reply
        return mcts.mermaid(best_child) + best_content

    async def progress(self, message: str):
        await self.emit_status("info", message, False)

    async def done(self):
        await self.emit_status("info", "Research complete", True)

    async def emit_message(self, message: str):
        await self.__current_event_emitter__(
            {"type": "message", "data": {"content": message}}
        )

    async def emit_replace(self, message: str):
        await self.__current_event_emitter__(
            {"type": "replace", "data": {"content": message}}
        )

    async def emit_status(self, level: str, message: str, done: bool):
        await self.__current_event_emitter__(
            {
                "type": "status",
                "data": {
                    "status": "complete" if done else "in_progress",
                    "level": level,
                    "description": message,
                    "done": done,
                },
            }
        )
