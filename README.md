# Tổng hợp kiến thức LangGraph, Agent Orchestration và System Design

## 1. LangGraph: Stateful Graph Execution

### 1.1 Khái niệm cơ bản

LangGraph là framework để xây dựng các ứng dụng LLM dưới dạng đồ thị có trạng thái (stateful graph), cho phép tạo ra các workflow phức tạp với khả năng quản lý trạng thái giữa các bước.

### 1.2 Stateful Graph Execution

Stateful graph execution trong LangGraph có nghĩa là graph có thể lưu và duy trì trạng thái qua từng bước, chứ không chạy kiểu stateless. Nhờ vậy mà ta có thể xử lý các tác vụ dài, resume giữa chừng, và giữ được context — ví dụ như chatbot nhiều lượt hội thoại.

**Đặc điểm chính:**

- **State Management**: Mỗi node trong graph có thể đọc và cập nhật trạng thái toàn cục
- **Persistent Memory**: Trạng thái được duy trì xuyên suốt quá trình thực thi
- **Conditional Routing**: Có thể định tuyến dựa trên trạng thái hiện tại

**Ví dụ minh họa:**

```python
from langgraph.graph import StateGraph
from typing import TypedDict, Annotated
import operator

# Định nghĩa state schema
class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    current_step: str
    user_input: str
    analysis_result: str

# Tạo graph
workflow = StateGraph(AgentState)

def analyze_input(state):
    # Xử lý input và cập nhật state
    analysis = f"Phân tích: {state['user_input']}"
    return {
        "analysis_result": analysis,
        "current_step": "completed_analysis"
    }

def generate_response(state):
    # Sử dụng kết quả phân tích từ state
    response = f"Dựa trên {state['analysis_result']}, tôi khuyên bạn..."
    return {
        "messages": [response],
        "current_step": "completed_response"
    }

# Thêm nodes
workflow.add_node("analyzer", analyze_input)
workflow.add_node("responder", generate_response)

# Định nghĩa flow
workflow.set_entry_point("analyzer")
workflow.add_edge("analyzer", "responder")
```

### 1.3 Node Branching

Node Branching là khả năng của LangGraph để điều hướng (routing) từ một node tới nhiều node khác nhau dựa trên điều kiện logic. Thay vì luôn đi theo một đường cố định, graph có thể "quyết định" đi theo nhánh nào tùy thuộc vào dữ liệu hiện tại.
Tại sao cần Node Branching?
Dynamic Workflow: Không phải lúc nào cũng cần thực hiện tất cả các bước
Conditional Logic: Xử lý các tình huống khác nhau
Error Handling: Có thể chuyển sang nhánh xử lý lỗi
User Input: Phản ứng theo lựa chọn của người dùng
Context-aware: Điều hướng dựa trên context/state hiện tại

**Conditional Routing:**

```python
def should_continue(state):
    # Logic điều kiện dựa trên state
    if state.get("analysis_result"):
        return "responder"
    else:
        return "error_handler"

# Thêm conditional edge
workflow.add_conditional_edges(
    "analyzer",
    should_continue,
    {
        "responder": "responder",
        "error_handler": "error_node"
    }
)
```

### 1.4 Tool Use Within Graphs

Cho phép node gọi tool (API, DB, …), giúp graph không chỉ “suy nghĩ” mà còn “hành động”.
**Tích hợp tools vào nodes:**

```python
from langchain.tools import DuckDuckGoSearchRun

def research_node(state):
    search = DuckDuckGoSearchRun()
    query = state.get("search_query")

    if query:
        results = search.run(query)
        return {
            "research_results": results,
            "current_step": "research_completed"
        }
    return {"current_step": "no_query"}

workflow.add_node("researcher", research_node)
```

### 1.5 Async Flow Management

Giúp graph xử lý nhiều task cùng lúc, tránh chờ đợi tuần tự → tăng hiệu năng.
**Xử lý bất đồng bộ:**

```python
import asyncio
from langgraph.graph import StateGraph

async def async_llm_call(state):
    # Gọi LLM bất đồng bộ
    response = await some_llm_api_call(state["prompt"])
    return {"llm_response": response}

async def async_tool_call(state):
    # Gọi tool bất đồng bộ
    result = await some_external_api(state["params"])
    return {"tool_result": result}

# Chạy graph bất đồng bộ
async def run_workflow():
    app = workflow.compile()
    result = await app.ainvoke(initial_state)
    return result
```

## 2. Agent Orchestration

### 2.1 Sự khác biệt giữa LangChain Agents và LangGraph Flows

**LangChain Agents:**

- **Cấu trúc**: Linear, reaction-based
  (Linear ở đây có nghĩa là luồng xử lý tuần tự, theo thứ tự cố định. Khác với graph-based flow có thể có nhiều nhánh và điều kiện phức tạp, linear flow đi theo một đường duy nhất từ đầu đến cuối.
  Reaction-based = hệ thống dựa vào phản ứng của LLM tại thời điểm input, không có kịch bản cố định)
- **Quản lý trạng thái**: Hạn chế, chủ yếu qua memory
- **Flow control**: Dựa trên agent's decision making
- **Use case**: Tốt cho tác vụ đơn giản, tương tác trực tiếp

**Ví dụ LangChain Agent:**

```python
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool

# Định nghĩa tools
def calculator_tool(expression):
    return eval(expression)

tools = [
    Tool(
        name="Calculator",
        func=calculator_tool,
        description="Tính toán biểu thức toán học"
    )
]

# Tạo agent
agent = create_react_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools)

# Sử dụng
result = agent_executor.invoke({"input": "Tính 25 * 4 + 10"})
```

**LangGraph Flows:**
LangGraph sử dụng mô hình đồ thị (graph) để điều khiển luồng thực thi của một hệ thống AI/agent.

Mỗi node (nút): đại diện cho một tác vụ (ví dụ: gọi LLM, gọi tool, xử lý dữ liệu, check điều kiện…).

Mỗi edge (cạnh): xác định chuyển tiếp (transition) từ node này sang node khác, thường dựa trên kết quả hoặc trạng thái.


- **Cấu trúc**: Graph-based, có thể song song và phức tạp
- **Quản lý trạng thái**: Mạnh mẽ, state được share giữa các nodes
- **Flow control**: routing rõ ràng, phân nhánh có điều kiện
- **Use case**: Workflow phức tạp, multi-step reasoning

**Ví dụ LangGraph Flow:**

```python
# Multi-agent coordination
class MultiAgentState(TypedDict):
    task: str
    researcher_output: str
    analyst_output: str
    final_report: str

def researcher_agent(state):
    # Agent nghiên cứu
    research = conduct_research(state["task"])
    return {"researcher_output": research}

def analyst_agent(state):
    # Agent phân tích
    analysis = analyze_data(state["researcher_output"])
    return {"analyst_output": analysis}

def report_writer(state):
    # Agent viết báo cáo
    report = write_report(state["researcher_output"], state["analyst_output"])
    return {"final_report": report}

# Tạo multi-agent workflow
multi_agent_graph = StateGraph(MultiAgentState)
multi_agent_graph.add_node("researcher", researcher_agent)
multi_agent_graph.add_node("analyst", analyst_agent)
multi_agent_graph.add_node("writer", report_writer)

multi_agent_graph.add_edge("researcher", "analyst")
multi_agent_graph.add_edge("analyst", "writer")
```

### 2.2 Tool Invocation Strategies - Chiến lược gọi công c

Khái niệm cơ bản

Tool Invocation là cách thức mà AI agents gọi và sử dụng các công cụ bên ngoài (tools) để thực hiện các tác vụ cụ thể. Đây là phần quan trọng vì hầu hết các tác vụ thực tế đều cần kết hợp nhiều tools khác nhau.

Tại sao cần nhiều strategies khác nhau?

Performance: Một số tasks có thể song song, một số phải tuần tự
Dependencies: Kết quả tool này làm input cho tool khác
Resource Management: Tránh overload hệ thống
Error Handling: Xử lý lỗi khác nhau cho từng pattern

**1. Sequential Tool Use (Sử dụng công cụ tuần tự)Khái niệm sâu hơn**
Sequential nghĩa là các tools được gọi lần lượt theo thứ tự, output của tool trước sẽ trở thành input của tool sau. Đây là pattern pipeline processing.
Khi nào nên dùng?

Có dependency chain: Tool B cần kết quả từ Tool A
Limited resources: Không muốn chạy nhiều tool cùng lúc
Debugging: Dễ trace và debug
Cost optimization: Một số API tính phí theo request

**1. Sequential Tool Use:**

```python
import time
from typing import Dict, Any
import logging

class SequentialToolPipeline:
    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def content_creation_pipeline(self, topic: str) -> Dict[str, Any]:
        """
        Pipeline tạo nội dung: Research → Outline → Write → Edit
        Mỗi bước cần kết quả từ bước trước
        """

        print(f"🚀 Bắt đầu pipeline tạo nội dung cho: {topic}")
        start_time = time.time()

        # Step 1: Research - Thu thập thông tin
        print("📚 Bước 1: Nghiên cứu chủ đề...")
        research_result = self.research_tool(topic)
        print(f"   → Tìm được {len(research_result.get('sources', []))} nguồn")

        # Step 2: Create Outline - Tạo outline dựa trên research
        print("📋 Bước 2: Tạo outline...")
        outline = self.outline_tool(research_result)
        print(f"   → Tạo outline với {len(outline.get('sections', []))} phần")

        # Step 3: Write Content - Viết nội dung dựa trên outline
        print("✍️  Bước 3: Viết nội dung...")
        content = self.writing_tool(research_result, outline)
        print(f"   → Viết được {len(content.get('text', ''))} ký tự")

        # Step 4: Edit & Polish - Chỉnh sửa dựa trên nội dung đã viết
        print("✨ Bước 4: Chỉnh sửa và hoàn thiện...")
        final_content = self.editing_tool(content, outline)
        print(f"   → Hoàn thành sau {len(final_content.get('revisions', []))} lần sửa")

        total_time = time.time() - start_time
        print(f"✅ Pipeline hoàn thành trong {total_time:.2f}s")

        return {
            "topic": topic,
            "research": research_result,
            "outline": outline,
            "content": content,
            "final_content": final_content,
            "total_time": total_time
        }

    def research_tool(self, topic: str) -> Dict:
        """Công cụ nghiên cứu - mô phỏng tìm kiếm thông tin"""
        time.sleep(2)  # Simulate API call
        return {
            "sources": [
                f"Wikipedia article about {topic}",
                f"Recent news about {topic}",
                f"Academic papers on {topic}"
            ],
            "key_points": [
                f"Key point 1 about {topic}",
                f"Key point 2 about {topic}",
                f"Key point 3 about {topic}"
            ]
        }

    def outline_tool(self, research_data: Dict) -> Dict:
        """Tạo outline dựa trên kết quả research"""
        time.sleep(1)  # Process research data
        key_points = research_data.get("key_points", [])

        return {
            "sections": [
                {"title": "Introduction", "points": key_points[:1]},
                {"title": "Main Content", "points": key_points[1:2]},
                {"title": "Conclusion", "points": key_points[2:]}
            ],
            "estimated_length": 1000
        }

    def writing_tool(self, research_data: Dict, outline: Dict) -> Dict:
        """Viết nội dung dựa trên research và outline"""
        time.sleep(3)  # Simulate content generation

        sections = outline.get("sections", [])
        content_parts = []

        for section in sections:
            content_parts.append(f"## {section['title']}\n")
            for point in section.get("points", []):
                content_parts.append(f"Based on research: {point}\n")

        return {
            "text": "\n".join(content_parts),
            "word_count": len(" ".join(content_parts).split()),
            "sections_written": len(sections)
        }

    def editing_tool(self, content: Dict, outline: Dict) -> Dict:
        """Chỉnh sửa và cải thiện nội dung"""
        time.sleep(1.5)  # Simulate editing process

        original_text = content.get("text", "")

        # Simulate editing improvements
        revisions = [
            "Fixed grammar and spelling",
            "Improved sentence structure",
            "Enhanced readability",
            "Added transitions between sections"
        ]

        return {
            "final_text": original_text + "\n\n[Edited and improved]",
            "revisions": revisions,
            "quality_score": 8.5,
            "ready_to_publish": True
        }

# Sử dụng Sequential Pipeline
pipeline = SequentialToolPipeline()
result = pipeline.content_creation_pipeline("Artificial Intelligence in Healthcare")
```

Ưu điểm của Sequential:

Predictable: Luồng xử lý rõ ràng, dễ predict
Resource efficient: Chỉ dùng 1 tool tại 1 thời điểm
Error isolation: Lỗi ở step nào dễ identify
Dependency handling: Tự nhiên handle dependencies

Nhược điểm:

Slow: Phải chờ từng step hoàn thành
Bottleneck: Step chậm nhất quyết định tốc độ tổng thể
Not scalable: Không tận dụng được parallel processing

**2. Parallel Tool Execution (Thực thi công cụ song song)**

Parallel execution nghĩa là nhiều tools chạy đồng thời, không phụ thuộc lẫn nhau. Sử dụng asyncio trong Python để achieve true concurrency.
Khi nào nên dùng?

Independent tasks: Các tools không phụ thuộc lẫn nhau
I/O intensive: Tools chủ yếu là API calls, file operations
Performance critical: Cần tối ưu tốc độ
Aggregation tasks: Cần collect data từ nhiều nguồn

```python
import asyncio
import aiohttp
import time
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor

class ParallelToolExecutor:
    def __init__(self):
        self.session = None
        self.executor = ThreadPoolExecutor(max_workers=10)

    async def __aenter__(self):
        """Async context manager để setup session"""
        self.session = aiohttp.ClientSession()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Cleanup session"""
        if self.session:
            await self.session.close()

    async def comprehensive_analysis(self, company_name: str) -> Dict[str, Any]:
        """
        Phân tích toàn diện công ty bằng cách gọi nhiều tools song song
        """
        print(f"🏢 Bắt đầu phân tích toàn diện: {company_name}")
        start_time = time.time()

        # Tạo các tasks độc lập chạy song song
        tasks = [
            self.get_company_info(company_name),
            self.get_financial_data(company_name),
            self.get_news_sentiment(company_name),
            self.get_competitor_analysis(company_name),
            self.get_market_trends(company_name),
            self.get_social_media_mentions(company_name)
        ]

        # Chạy tất cả tasks song song
        print("🚀 Đang thực hiện 6 tasks song song...")
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Xử lý kết quả
        company_info, financial_data, news_sentiment, competitors, market_trends, social_media = results

        # Handle exceptions
        final_results = {}
        task_names = ["company_info", "financial_data", "news_sentiment", "competitors", "market_trends", "social_media"]

        for i, result in enumerate(results):
            if isinstance(result, Exception):
                print(f"❌ {task_names[i]} failed: {result}")
                final_results[task_names[i]] = {"error": str(result), "status": "failed"}
            else:
                print(f"✅ {task_names[i]} completed successfully")
                final_results[task_names[i]] = result

        total_time = time.time() - start_time
        print(f"🎯 Hoàn thành phân tích trong {total_time:.2f}s")

        # Tổng hợp kết quả
        final_results["summary"] = self.generate_summary(final_results)
        final_results["analysis_time"] = total_time

        return final_results

    async def get_company_info(self, company_name: str) -> Dict:
        """Tool lấy thông tin cơ bản công ty"""
        await asyncio.sleep(1.5)  # Simulate API call latency
        return {
            "name": company_name,
            "industry": "Technology",
            "founded": "2010",
            "employees": 50000,
            "headquarters": "San Francisco, CA"
        }

    async def get_financial_data(self, company_name: str) -> Dict:
        """Tool lấy dữ liệu tài chính"""
        await asyncio.sleep(2.0)  # Slower API
        return {
            "revenue": "$10.5B",
            "profit_margin": "15.2%",
            "debt_to_equity": "0.3",
            "pe_ratio": "22.5",
            "market_cap": "$150B"
        }

    async def get_news_sentiment(self, company_name: str) -> Dict:
        """Tool phân tích sentiment từ tin tức"""
        await asyncio.sleep(1.8)
        return {
            "overall_sentiment": "positive",
            "sentiment_score": 0.72,
            "positive_mentions": 145,
            "negative_mentions": 23,
            "neutral_mentions": 87
        }

    async def get_competitor_analysis(self, company_name: str) -> Dict:
        """Tool phân tích đối thủ cạnh tranh"""
        await asyncio.sleep(2.5)  # Complex analysis takes longer
        return {
            "main_competitors": ["Company A", "Company B", "Company C"],
            "market_position": "2nd place",
            "competitive_advantages": ["Innovation", "Brand recognition", "Global reach"],
            "threats": ["New entrants", "Regulatory changes"]
        }

    async def get_market_trends(self, company_name: str) -> Dict:
        """Tool phân tích xu hướng thị trường"""
        await asyncio.sleep(1.2)
        return {
            "industry_growth": "12% YoY",
            "emerging_trends": ["AI adoption", "Sustainability focus", "Remote work"],
            "market_opportunities": ["Emerging markets", "New product categories"]
        }

    async def get_social_media_mentions(self, company_name: str) -> Dict:
        """Tool theo dõi social media"""
        await asyncio.sleep(0.8)  # Fastest API
        return {
            "total_mentions": 15670,
            "engagement_rate": "3.2%",
            "top_platforms": ["Twitter", "LinkedIn", "Reddit"],
            "trending_topics": ["#innovation", "#sustainability", "#growth"]
        }

    def generate_summary(self, analysis_data: Dict) -> Dict:
        """Tổng hợp kết quả phân tích"""
        successful_tasks = sum(1 for v in analysis_data.values()
                             if isinstance(v, dict) and "error" not in v)

        return {
            "total_data_points": successful_tasks,
            "analysis_completeness": f"{(successful_tasks/6)*100:.1f}%",
            "key_insights": [
                "Strong financial performance",
                "Positive market sentiment",
                "Competitive market position"
            ],
            "recommendations": [
                "Continue innovation investments",
                "Monitor competitive threats",
                "Expand in emerging markets"
            ]
        }

# Sử dụng Parallel Tool Executor
async def demo_parallel_analysis():
    async with ParallelToolExecutor() as executor:
        results = await executor.comprehensive_analysis("TechCorp Inc")

        print("\n📊 KẾT QUẢ PHÂN TÍCH:")
        print("="*50)
        for key, value in results.items():
            if key != "summary":
                print(f"{key.upper()}: {value}")

        print(f"\n🎯 SUMMARY: {results['summary']}")

# Chạy demo
# asyncio.run(demo_parallel_analysis())
```

### 2.3 Memory Strategies

Memory trong Agent systems là khả năng lưu trữ và truy xuất thông tin từ các tương tác trước đó. Có nhiều loại memory khác nhau phục vụ các mục đích khác nhau.

#### 2.3.1 Short-term Memory (Bộ nhớ ngắn hạn)

**Khái niệm:**
Lưu trữ thông tin trong phiên làm việc hiện tại (conversation session). Thường là conversation history, context hiện tại.

**ConversationBufferMemory - Bộ nhớ đệm hội thoại:**

```python
from langchain.memory import ConversationBufferMemory
from langchain.schema import HumanMessage, AIMessage

class ConversationState(TypedDict):
    messages: list
    memory: dict
    user_context: dict

class ShortTermMemoryManager:
    def __init__(self, max_messages=20):
        self.memory = ConversationBufferMemory(
            return_messages=True,
            max_token_limit=2000
        )
        self.max_messages = max_messages

    def conversation_node(self, state):
        """Node xử lý với short-term memory"""

        # Load previous conversation
        previous_messages = state.get("messages", [])

        # Add to memory buffer
        for msg in previous_messages:
            if isinstance(msg, dict):
                if msg.get("type") == "human":
                    self.memory.chat_memory.add_user_message(msg["content"])
                elif msg.get("type") == "ai":
                    self.memory.chat_memory.add_ai_message(msg["content"])

        # Get current context for LLM
        memory_context = self.memory.buffer
        current_input = state.get("current_input", "")

        # Generate response with memory context
        prompt = f"""
        Previous conversation:
        {memory_context}

        Current user input: {current_input}

        Please respond considering the conversation history:
        """

        # Simulate LLM call
        response = self._generate_response(prompt)

        # Update memory
        self.memory.chat_memory.add_user_message(current_input)
        self.memory.chat_memory.add_ai_message(response)

        # Maintain memory size limit
        if len(self.memory.chat_memory.messages) > self.max_messages * 2:
            # Remove oldest messages (keep recent ones)
            messages_to_keep = self.memory.chat_memory.messages[-self.max_messages * 2:]
            self.memory.chat_memory.messages = messages_to_keep

        return {
            "messages": previous_messages + [
                {"type": "human", "content": current_input},
                {"type": "ai", "content": response}
            ],
            "memory_context": memory_context,
            "last_response": response
        }

    def _generate_response(self, prompt):
        # Simulate LLM response
        return f"Response based on: {prompt[:100]}..."

# ConversationSummaryMemory - Tóm tắt hội thoại
class ConversationSummaryManager:
    def __init__(self, llm):
        self.llm = llm
        self.summary = ""
        self.recent_messages = []
        self.max_recent_messages = 5

    def update_memory(self, human_input: str, ai_response: str):
        """Cập nhật memory với message mới"""

        # Add to recent messages
        self.recent_messages.extend([
            {"type": "human", "content": human_input},
            {"type": "ai", "content": ai_response}
        ])

        # If too many recent messages, summarize older ones
        if len(self.recent_messages) > self.max_recent_messages * 2:
            # Take messages to summarize
            messages_to_summarize = self.recent_messages[:-self.max_recent_messages * 2]

            # Create summary
            conversation_text = "\n".join([
                f"Human: {msg['content']}" if msg["type"] == "human"
                else f"AI: {msg['content']}"
                for msg in messages_to_summarize
            ])

            new_summary = self._summarize_conversation(conversation_text)

            # Update summary
            if self.summary:
                self.summary = f"{self.summary}\n\nRecent summary: {new_summary}"
            else:
                self.summary = new_summary

            # Keep only recent messages
            self.recent_messages = self.recent_messages[-self.max_recent_messages * 2:]

    def get_memory_context(self):
        """Lấy context cho LLM"""
        context = ""
        if self.summary:
            context += f"Conversation summary: {self.summary}\n\n"

        if self.recent_messages:
            context += "Recent conversation:\n"
            for msg in self.recent_messages:
                speaker = "Human" if msg["type"] == "human" else "AI"
                context += f"{speaker}: {msg['content']}\n"

        return context

    def _summarize_conversation(self, conversation_text):
        prompt = f"""
        Summarize the following conversation in Vietnamese, highlighting key points:

        {conversation_text}

        Summary:
        """
        return self.llm(prompt)
```

**ConversationBufferWindowMemory - Bộ nhớ cửa sổ trượt:**

```python
class WindowMemoryManager:
    def __init__(self, window_size=10):
        self.window_size = window_size
        self.messages = []

    def add_message(self, role: str, content: str):
        """Thêm message mới và maintain window size"""
        self.messages.append({"role": role, "content": content})

        # Maintain window size
        if len(self.messages) > self.window_size:
            self.messages = self.messages[-self.window_size:]

    def get_context(self):
        """Lấy context từ window hiện tại"""
        return "\n".join([
            f"{msg['role']}: {msg['content']}"
            for msg in self.messages
        ])

    def get_relevant_context(self, current_query: str, similarity_threshold=0.5):
        """Lấy context relevant với query hiện tại"""
        # Simplified similarity check (trong thực tế dùng embedding similarity)
        relevant_messages = []

        for msg in self.messages:
            # Simple keyword matching (thay bằng embedding similarity)
            common_words = set(current_query.lower().split()) & set(msg['content'].lower().split())
            similarity_score = len(common_words) / max(len(current_query.split()), 1)

            if similarity_score >= similarity_threshold:
                relevant_messages.append(msg)

        return relevant_messages
```

#### 2.3.2 Long-term Memory (Bộ nhớ dài hạn)

**Khái niệm:**
Lưu trữ thông tin lâu dài qua nhiều sessions. Thường dùng vector database để lưu trữ và tìm kiếm.

**Vector-based Memory với Embedding:**

```python
from langchain.vectorstores import Chroma, FAISS
from langchain.embeddings import OpenAIEmbeddings
from langchain.docstore.document import Document
import numpy as np
from datetime import datetime
import json

class LongTermMemoryManager:
    def __init__(self, user_id: str):
        self.user_id = user_id
        self.embeddings = OpenAIEmbeddings()

        # Initialize vector store for this user
        self.vectorstore = FAISS.from_texts(
            ["Initial memory"],
            self.embeddings,
            metadatas=[{"timestamp": datetime.now().isoformat(), "type": "system"}]
        )

        # Memory categories
        self.memory_types = {
            "facts": "Personal facts about the user",
            "preferences": "User preferences and likes/dislikes",
            "history": "Conversation history summaries",
            "context": "Contextual information about user's situation"
        }

    def store_memory(self, content: str, memory_type: str = "general", metadata: dict = None):
        """Lưu trữ memory mới"""

        # Prepare metadata
        if metadata is None:
            metadata = {}

        metadata.update({
            "user_id": self.user_id,
            "memory_type": memory_type,
            "timestamp": datetime.now().isoformat()
        })

        # Create document
        doc = Document(page_content=content, metadata=metadata)

        # Add to vector store
        self.vectorstore.add_documents([doc])

        print(f"💾 Stored memory: {content[:50]}... (type: {memory_type})")

    def retrieve_relevant_memories(self, query: str, k: int = 5, memory_type: str = None):
        """Tìm kiếm memories liên quan"""

        # Basic similarity search
        if memory_type:
            # Filter by memory type
            filter_dict = {"memory_type": memory_type}
            relevant_docs = self.vectorstore.similarity_search(
                query, k=k, filter=filter_dict
            )
        else:
            relevant_docs = self.vectorstore.similarity_search(query, k=k)

        return [
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
                "relevance_score": self._calculate_relevance(query, doc.page_content)
            }
            for doc in relevant_docs
        ]

    def update_user_profile(self, facts: dict):
        """Cập nhật thông tin user profile"""

        for key, value in facts.items():
            fact_content = f"User {key}: {value}"
            self.store_memory(
                content=fact_content,
                memory_type="facts",
                metadata={"fact_category": key}
            )

    def get_user_context(self, current_query: str):
        """Lấy context về user cho query hiện tại"""

        # Get relevant memories from different categories
        recent_history = self.retrieve_relevant_memories(
            current_query, k=3, memory_type="history"
        )

        user_facts = self.retrieve_relevant_memories(
            current_query, k=2, memory_type="facts"
        )

        preferences = self.retrieve_relevant_memories(
            current_query, k=2, memory_type="preferences"
        )

        # Build context
        context = []

        if user_facts:
            context.append("User Information:")
            for fact in user_facts:
                context.append(f"- {fact['content']}")

        if preferences:
            context.append("\nUser Preferences:")
            for pref in preferences:
                context.append(f"- {pref['content']}")

        if recent_history:
            context.append("\nRelevant Conversation History:")
            for hist in recent_history:
                context.append(f"- {hist['content']}")

        return "\n".join(context)

    def _calculate_relevance(self, query: str, content: str):
        """Calculate simple relevance score"""
        query_words = set(query# Tổng hợp kiến thức LangGraph, Agent Orchestration và System Design)

```

## 3. System Design: LLM Application với RAG

### 3.1 Kiến trúc RAG cơ bản

**Components chính:**

- **Document Ingestion**: Thu thập và xử lý documents
- **Embedding & Indexing**: Tạo vector embeddings và lưu trữ
- **Retrieval**: Tìm kiếm relevant context
- **Generation**: Sinh response dựa trên retrieved context

**Ví dụ implementation:**

```python
from langchain.document_loaders import DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Pinecone
from langchain.chains import RetrievalQA

class RAGSystem:
    def __init__(self):
        self.embeddings = OpenAIEmbeddings()
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        self.vectorstore = None
        self.qa_chain = None

    def ingest_documents(self, document_path):
        # Load documents
        loader = DirectoryLoader(document_path)
        documents = loader.load()

        # Split documents
        texts = self.text_splitter.split_documents(documents)

        # Create vector store
        self.vectorstore = Pinecone.from_documents(
            texts,
            self.embeddings,
            index_name="rag-index"
        )

        # Setup QA chain
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=self.vectorstore.as_retriever()
        )

    def query(self, question):
        if not self.qa_chain:
            raise ValueError("System chưa được khởi tạo với documents")

        return self.qa_chain.run(question)
```

### 3.2 Advanced Embedding Strategies

Embedding là cách biểu diễn text dưới dạng vectors số thực trong không gian nhiều chiều, giúp máy tính hiểu được ý nghĩa ngữ nghĩa của văn bản.

**1. Hybrid Search (Dense + Sparse):**
Khái niệm Dense vs Sparse

Dense Retrieval (Vector Search):

Đặc điểm: Sử dụng vectors dày đặc (mọi dimension có giá trị)
Ưu điểm: Hiểu được ngữ nghĩa, tìm được câu có ý nghĩa tương tự
Nhược điểm: Có thể miss exact keyword matches

Sparse Retrieval (Keyword Search - BM25):

Đặc điểm: Sử dụng vectors thưa thớt (chỉ một số dimensions có giá trị)
Ưu điểm: Tuyệt vời cho exact matches, proper nouns, technical terms
Nhược điểm: Không hiểu ngữ nghĩa

```python
from langchain.retrievers import BM25Retriever, EnsembleRetriever

def create_hybrid_retriever(documents):
    # Dense retriever (vector search)
    dense_retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

    # Sparse retriever (keyword search)
    sparse_retriever = BM25Retriever.from_documents(documents)
    sparse_retriever.k = 10

    # Combine both
    ensemble_retriever = EnsembleRetriever(
        retrievers=[dense_retriever, sparse_retriever],
        weights=[0.7, 0.3]  # 70% vector, 30% keyword
    )

    return ensemble_retriever
```

**2. Multi-vector Retrieval:**

Khái niệm
Multi-vector Retrieval sử dụng nhiều embedding models khác nhau để tìm kiếm, sau đó kết hợp và re-rank kết quả. Mỗi model có strengths khác nhau:

OpenAI embeddings: Tốt cho general semantic understanding
Sentence-BERT: Tốt cho sentence similarity
Domain-specific models: Tối ưu cho specific domains
Multilingual models: Tốt cho cross-language retrieval

```python
def multi_vector_retrieval(query, vectorstore):
    # Multiple embedding strategies
    embeddings_openai = OpenAIEmbeddings()
    embeddings_sentence = SentenceTransformerEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    # Search with different embeddings
    results_openai = vectorstore.similarity_search(
        query, k=5, embedding=embeddings_openai
    )
    results_sentence = vectorstore.similarity_search(
        query, k=5, embedding=embeddings_sentence
    )

    # Combine and re-rank results
    combined_results = combine_and_rerank(results_openai, results_sentence)

    return combined_results
```

### 3.3 Observability & Logging

**1. Comprehensive Logging:**

```python
import logging
import json
from datetime import datetime

class RAGLogger:
    def __init__(self):
        self.logger = logging.getLogger("RAG_System")
        handler = logging.FileHandler("rag_system.log")
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        handler.setFormatter(formatter)
        self.logger.addHandler(handler)
        self.logger.setLevel(logging.INFO)

    def log_query(self, query, retrieved_docs, response, latency):
        log_data = {
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "retrieved_docs_count": len(retrieved_docs),
            "retrieved_docs": [doc.page_content[:100] for doc in retrieved_docs],
            "response_length": len(response),
            "latency_ms": latency * 1000
        }
        self.logger.info(json.dumps(log_data))

    def log_error(self, error, context):
        error_data = {
            "timestamp": datetime.now().isoformat(),
            "error": str(error),
            "context": context
        }
        self.logger.error(json.dumps(error_data))
```

**2. Performance Monitoring:**

```python
import time
from functools import wraps

def monitor_performance(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        try:
            result = func(*args, **kwargs)
            latency = time.time() - start_time

            # Log successful operation
            logger.info(f"{func.__name__} completed in {latency:.2f}s")
            return result

        except Exception as e:
            latency = time.time() - start_time
            logger.error(f"{func.__name__} failed after {latency:.2f}s: {str(e)}")
            raise

    return wrapper

class MonitoredRAGSystem(RAGSystem):
    @monitor_performance
    def query(self, question):
        return super().query(question)

    @monitor_performance
    def retrieve_documents(self, query):
        return self.vectorstore.similarity_search(query)
```

### 3.4 Feedback Loops

**1. User Feedback Collection:**

```python
from dataclasses import dataclass
from typing import Optional
import sqlite3

@dataclass
class Feedback:
    query: str
    response: str
    user_rating: int  # 1-5
    user_comment: Optional[str]
    timestamp: datetime

class FeedbackManager:
    def __init__(self, db_path="feedback.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY,
                query TEXT,
                response TEXT,
                rating INTEGER,
                comment TEXT,
                timestamp TEXT
            )
        """)
        conn.close()

    def collect_feedback(self, feedback: Feedback):
        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            INSERT INTO feedback (query, response, rating, comment, timestamp)
            VALUES (?, ?, ?, ?, ?)
        """, (feedback.query, feedback.response, feedback.user_rating,
              feedback.user_comment, feedback.timestamp.isoformat()))
        conn.commit()
        conn.close()

    def get_low_rated_queries(self, threshold=3):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.execute("""
            SELECT query, AVG(rating) as avg_rating, COUNT(*) as count
            FROM feedback
            GROUP BY query
            HAVING avg_rating < ?
            ORDER BY count DESC
        """, (threshold,))
        results = cursor.fetchall()
        conn.close()
        return results
```

**2. Automated Improvement:**

```python
class AdaptiveRAGSystem(RAGSystem):
    def __init__(self):
        super().__init__()
        self.feedback_manager = FeedbackManager()
        self.query_improvements = {}

    def query_with_feedback(self, question):
        # Get initial response
        response = self.query(question)

        # Check for previous feedback on similar queries
        similar_queries = self._find_similar_queries(question)
        if similar_queries:
            # Apply learned improvements
            improved_response = self._apply_improvements(question, response)
            return improved_response

        return response

    def _find_similar_queries(self, query):
        # Use embedding similarity to find related queries
        query_embedding = self.embeddings.embed_query(query)
        # Compare with stored query embeddings
        # Return similar queries that had feedback
        pass

    def learn_from_feedback(self):
        # Analyze low-rated queries
        low_rated = self.feedback_manager.get_low_rated_queries()

        for query, rating, count in low_rated:
            # Analyze what went wrong
            # Update retrieval strategy or prompt templates
            improvement_strategy = self._analyze_failure(query, rating)
            self.query_improvements[query] = improvement_strategy
```

### 3.5 Fallback Strategies

**1. Multi-level Fallbacks:**

```python
class RobustRAGSystem:
    def __init__(self):
        self.primary_llm = OpenAI(model="gpt-4")
        self.fallback_llm = OpenAI(model="gpt-3.5-turbo")
        self.vectorstore_primary = PineconeVectorStore()
        self.vectorstore_fallback = ChromaVectorStore()

    def query_with_fallbacks(self, question):
        try:
            # Primary attempt
            docs = self.vectorstore_primary.similarity_search(question)
            response = self._generate_response(docs, question, self.primary_llm)

            if self._is_response_quality_good(response):
                return response
            else:
                raise ValueError("Response quality insufficient")

        except Exception as e:
            self.logger.warning(f"Primary system failed: {e}")

            try:
                # Fallback 1: Different vectorstore, same LLM
                docs = self.vectorstore_fallback.similarity_search(question)
                response = self._generate_response(docs, question, self.primary_llm)
                return response

            except Exception as e:
                self.logger.warning(f"Fallback 1 failed: {e}")

                try:
                    # Fallback 2: Fallback LLM
                    response = self._generate_response(docs, question, self.fallback_llm)
                    return response

                except Exception as e:
                    self.logger.error(f"All systems failed: {e}")
                    # Final fallback
                    return self._generate_default_response(question)

    def _is_response_quality_good(self, response):
        # Quality checks
        if len(response) < 50:
            return False
        if "I don't know" in response.lower():
            return False
        # Add more quality checks
        return True

    def _generate_default_response(self, question):
        return f"Tôi xin lỗi, hiện tại tôi không thể trả lời câu hỏi '{question}'. Vui lòng thử lại sau hoặc liên hệ bộ phận hỗ trợ."
```

**2. Circuit Breaker Pattern:**

```python
import time
from enum import Enum

class CircuitState(Enum):
    CLOSED = "closed"    # Normal operation
    OPEN = "open"        # Failing, reject requests
    HALF_OPEN = "half_open"  # Testing if service recovered

class CircuitBreaker:
    def __init__(self, failure_threshold=5, timeout=60):
        self.failure_threshold = failure_threshold
        self.timeout = timeout
        self.failure_count = 0
        self.last_failure_time = None
        self.state = CircuitState.CLOSED

    def call(self, func, *args, **kwargs):
        if self.state == CircuitState.OPEN:
            if time.time() - self.last_failure_time > self.timeout:
                self.state = CircuitState.HALF_OPEN
            else:
                raise Exception("Circuit breaker is OPEN")

        try:
            result = func(*args, **kwargs)
            self._on_success()
            return result
        except Exception as e:
            self._on_failure()
            raise

    def _on_success(self):
        self.failure_count = 0
        self.state = CircuitState.CLOSED

    def _on_failure(self):
        self.failure_count += 1
        self.last_failure_time = time.time()

        if self.failure_count >= self.failure_threshold:
            self.state = CircuitState.OPEN

# Sử dụng Circuit Breaker
class ProtectedRAGSystem(RAGSystem):
    def __init__(self):
        super().__init__()
        self.circuit_breaker = CircuitBreaker()

    def query(self, question):
        try:
            return self.circuit_breaker.call(super().query, question)
        except Exception:
            # Fallback when circuit is open
            return "Hệ thống tạm thời gặp sự cố. Vui lòng thử lại sau."
```

## Kết luận

Việc thiết kế một hệ thống LLM production-ready đòi hỏi sự kết hợp của:

1. **LangGraph** để quản lý workflow phức tạp với stateful execution
2. **Agent Orchestration** thông minh để phối hợp các tác vụ
3. **Robust System Design** với RAG, monitoring, và fallback strategies

Mỗi component cần được thiết kế với khả năng mở rộng, độ tin cậy và khả năng quan sát để đảm bảo hệ thống hoạt động ổn định trong môi trường production.
