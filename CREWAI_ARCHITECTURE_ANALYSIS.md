# CrewAI Multi-Agent Architecture Analysis
# Amazon Bedrock AgentCore Runtime Implementation

## Executive Summary

This document provides a comprehensive architectural analysis of the CrewAI multi-agent implementation hosted on Amazon Bedrock AgentCore Runtime. The implementation demonstrates a research crew consisting of two collaborative agents (researcher and analyst) that work together to research topics and generate comprehensive reports using Amazon Bedrock's Claude Haiku 4.5 model.

**Key Components:**
- **Agentic Framework:** CrewAI
- **LLM Model:** Anthropic Claude Haiku 4.5 (via Amazon Bedrock)
- **Hosting Platform:** Amazon Bedrock AgentCore Runtime
- **Agent Pattern:** Sequential multi-agent collaboration
- **Tools:** DuckDuckGo web search integration

---

## Table of Contents

1. [Agent Structure and Roles](#1-agent-structure-and-roles)
2. [Multi-Agent Collaboration Patterns](#2-multi-agent-collaboration-patterns)
3. [Amazon Bedrock Integration](#3-amazon-bedrock-integration)
4. [Task Definition and Workflow](#4-task-definition-and-workflow)
5. [Tool Integration Patterns](#5-tool-integration-patterns)
6. [Communication and Coordination](#6-communication-and-coordination)
7. [AgentCore Runtime Hosting](#7-agentcore-runtime-hosting)
8. [Deployment Architecture](#8-deployment-architecture)
9. [Code References](#9-code-references)

---

## 1. Agent Structure and Roles

### Overview

The implementation features a two-agent research crew where each agent has a specialized role and capabilities:


### 1.1 Researcher Agent

**Role:** Senior Research Specialist  
**Primary Function:** Information gathering and research

**Configuration (from agents.yaml):**
```yaml
researcher:
  role: >
    Senior Research Specialist for {topic}
  goal: >
    Find comprehensive and accurate information about {topic}
    with a focus on recent developments and key insights
  backstory: >
    You are an experienced research specialist with a talent for
    finding relevant information from various sources. You excel at
    organizing information in a clear and structured manner, making
    complex topics accessible to others.
  llm: bedrock/global.anthropic.claude-haiku-4-5-20251001-v1:0
```

**Key Characteristics:**
- Equipped with SearchTool for web research capabilities
- Focuses on finding comprehensive and accurate information
- Organizes information in structured manner
- Uses Amazon Bedrock Claude Haiku 4.5 model

**Implementation (from crew.py):**
```python
@agent
def researcher(self) -> Agent:
    return Agent(
        config=self.agents_config['researcher'],
        verbose=True,
        tools=[SearchTool()]
    )
```

### 1.2 Analyst Agent

**Role:** Data Analyst and Report Writer  
**Primary Function:** Analysis and report generation

**Configuration (from agents.yaml):**
```yaml
analyst:
  role: >
    Data Analyst and Report Writer for {topic}
  goal: >
    Analyze research findings and create a comprehensive, well-structured
    report that presents insights in a clear and engaging way
  backstory: >
    You are a skilled analyst with a background in data interpretation
    and technical writing. You have a talent for identifying patterns
    and extracting meaningful insights from research data, then
    communicating those insights effectively through well-crafted reports.
  llm: bedrock/global.anthropic.claude-haiku-4-5-20251001-v1:0
```

**Key Characteristics:**
- No tools required (relies on researcher's findings)
- Specializes in analysis and synthesis
- Produces professional, well-structured reports
- Uses same LLM model for consistency

**Implementation (from crew.py):**
```python
@agent
def analyst(self) -> Agent:
    return Agent(
        config=self.agents_config['analyst'],
        verbose=True
    )
```

### 1.3 Agent Design Patterns

**Separation of Concerns:**
- **Researcher:** External data gathering (tool-equipped)
- **Analyst:** Internal processing and synthesis (tool-free)

**Persona-Based Design:**
- Each agent has a defined backstory and expertise
- Role-appropriate capabilities and tools
- Clear goal definitions

---

## 2. Multi-Agent Collaboration Patterns

### 2.1 Crew Orchestration

The implementation uses CrewAI's crew orchestration pattern:

```python
@crew
def crew(self) -> Crew:
    """Creates the research crew"""
    return Crew(
        agents=self.agents,
        tasks=self.tasks,
        process=Process.sequential,
        verbose=True,
    )
```

**Key Features:**
- **Sequential Processing:** Tasks execute in defined order
- **Agent-Task Assignment:** Tasks explicitly assigned to agents
- **Verbose Mode:** Enables detailed logging of agent activities

### 2.2 Collaboration Flow

```
User Input (Topic)
      ↓
[Researcher Agent]
  - Searches web
  - Gathers information
  - Structures findings
      ↓
[Research Output]
      ↓
[Analyst Agent]
  - Receives research
  - Analyzes patterns
  - Generates report
      ↓
[Final Report]
```

### 2.3 Task Dependencies

The crew uses context-based dependencies:

```yaml
analysis_task:
  agent: analyst
  context:
    - research_task  # Analyst depends on researcher's output
```

**Benefits:**
- Ensures proper execution order
- Enables information flow between agents
- Maintains data integrity

---

## 3. Amazon Bedrock Integration

### 3.1 Model Configuration

Both agents use Amazon Bedrock's Claude Haiku 4.5 model:

```yaml
llm: bedrock/global.anthropic.claude-haiku-4-5-20251001-v1:0
```

**Model Selection Rationale:**
- **Fast Response:** Haiku optimized for speed
- **Cost-Effective:** Lower cost per token
- **Capable:** Sufficient for research and analysis tasks
- **Bedrock Native:** Fully managed service integration

### 3.2 LLM Invocation Pattern

CrewAI automatically handles:
- Model initialization
- Prompt construction
- Response parsing
- Error handling

**Behind the scenes:**
```python
# CrewAI manages this internally
bedrock_client = boto3.client('bedrock-runtime')
response = bedrock_client.invoke_model(
    modelId='anthropic.claude-haiku-4-5-20251001-v1:0',
    body=json.dumps(prompt_payload)
)
```

### 3.3 Integration Benefits

1. **Serverless:** No model hosting required
2. **Scalable:** Automatic scaling with demand
3. **Secure:** IAM-based access control
4. **Global Access:** Cross-region model availability

---

## 4. Task Definition and Workflow

### 4.1 Research Task

**Purpose:** Comprehensive information gathering


```yaml
research_task:
  description: >
    Conduct thorough research on {topic}. Focus on:
    1. Key concepts and definitions
    2. Historical development and recent trends
    3. Major challenges and opportunities
    4. Notable applications or case studies
    5. Future outlook and potential developments
  expected_output: >
    A comprehensive research document with well-organized sections covering
    all the requested aspects of {topic}.
  agent: researcher
```

**Implementation:**
```python
@task
def research_task(self) -> Task:
    return Task(
        config=self.tasks_config['research_task']
    )
```

### 4.2 Analysis Task

**Purpose:** Synthesize research into actionable report

```yaml
analysis_task:
  description: >
    Analyze the research findings and create a comprehensive report on {topic}.
    Your report should:
    1. State the topic and begin with an executive summary
    2. Include all key information from the research
    3. Provide insightful analysis of trends and patterns
    4. Offer recommendations or future considerations
    5. Be formatted in a professional, easy-to-read style
  expected_output: >
    A polished, professional report on {topic} that presents the research
    findings with added analysis and insights.
  agent: analyst
  context:
    - research_task
```

**Implementation:**
```python
@task
def analysis_task(self) -> Task:
    return Task(
        config=self.tasks_config['analysis_task']
    )
```

### 4.3 Workflow Execution

**Local Execution:**
```python
def run():
    inputs = {'topic': 'Artificial Intelligence in Healthcare'}
    result = ResearchCrew().crew().kickoff(inputs=inputs)
    print(result.raw)
```

**Runtime Execution (AgentCore):**
```python
@app.entrypoint
def agent_invocation(payload, context):
    user_message = payload.get("prompt", "Artificial Intelligence in Healthcare")
    research_crew_instance = ResearchCrew()
    crew = research_crew_instance.crew()
    result = crew.kickoff(inputs={'topic': user_message})
    return {"result": result.raw}
```

### 4.4 Task Design Patterns

**Structured Prompting:**
- Numbered requirements for clarity
- Specific output expectations
- Clear scope definition

**Context Chaining:**
- Output from one task feeds next
- Maintains information continuity
- Enables complex workflows

---

## 5. Tool Integration Patterns

### 5.1 Custom Search Tool

The implementation uses a custom BaseTool wrapper:

```python
from crewai.tools import BaseTool
from langchain_community.tools import DuckDuckGoSearchRun
from pydantic import Field

class SearchTool(BaseTool):
    name: str = "Search"
    description: str = "Useful for searching the web for information."
    search: DuckDuckGoSearchRun = Field(default_factory=DuckDuckGoSearchRun)
    
    def _run(self, query: str) -> str:
        """Execute the search query and return results"""
        try:
            return self.search.invoke(query)
        except Exception as e:
            return f"Error performing search: {str(e)}"
```

**Design Decisions:**
- **Error Handling:** Graceful failure with error messages
- **Lazy Initialization:** Field with default_factory
- **Simple Interface:** Single _run method
- **Type Safety:** Pydantic validation

### 5.2 Tool Assignment

Tools are assigned at agent creation:

```python
@agent
def researcher(self) -> Agent:
    return Agent(
        config=self.agents_config['researcher'],
        verbose=True,
        tools=[SearchTool()]  # Tool assignment
    )
```

### 5.3 Alternative Tool Options

The notebook shows SerperDevTool as an alternative:

```python
# Alternative: SerperDevTool for Google search
# from crewai_tools import SerperDevTool
# tools=[SerperDevTool()]
```

**Tool Selection Criteria:**
- **DuckDuckGo:** No API key required, privacy-focused
- **SerperDev:** More comprehensive, requires API key

### 5.4 Tool Usage Flow

```
1. Agent receives task
2. Agent formulates search query
3. SearchTool invoked with query
4. DuckDuckGo returns results
5. Agent processes results
6. Agent incorporates into response
```

---

## 6. Communication and Coordination

### 6.1 Inter-Agent Communication

**Implicit Communication via Task Context:**

```python
# Analyst receives researcher output automatically
analysis_task:
  context:
    - research_task  # Output passed implicitly
```

**No Direct Agent-to-Agent Communication:**
- Agents don't directly message each other
- Communication through task outputs
- CrewAI framework manages data flow

### 6.2 Payload Structure

**Input Payload:**
```python
payload = {
    "prompt": "Artificial Intelligence in Healthcare"
}
```

**Output Structure:**
```python
response = {
    "result": result.raw  # Final report text
}
```

### 6.3 Context Object

The runtime provides context information:

```python
@app.entrypoint
def agent_invocation(payload, context):
    # context contains runtime metadata
    print("Context:", context)
```

**Context Information Includes:**
- Request ID
- Invocation metadata
- Runtime environment details

### 6.4 Synchronous Execution

**Key Design Choice:**

```python
# Synchronous execution avoids event loop issues
result = crew.kickoff(inputs={'topic': user_message})
```

**Benefits:**
- Simpler error handling
- Predictable execution flow
- Easier debugging
- Compatible with AgentCore runtime

---

## 7. AgentCore Runtime Hosting

### 7.1 Runtime Integration

**Core Components:**

```python
from bedrock_agentcore.runtime import BedrockAgentCoreApp

app = BedrockAgentCoreApp()

@app.entrypoint
def agent_invocation(payload, context):
    # Handler logic here
    return response
```

**Key Concepts:**
- **BedrockAgentCoreApp:** Main application wrapper
- **@app.entrypoint:** Decorator marks entry point
- **Handler Pattern:** Request/response function signature

### 7.2 Local vs Remote Entrypoints

**Local Entrypoint (main.py):**
```python
def run():
    inputs = {'topic': 'Artificial Intelligence in Healthcare'}
    result = ResearchCrew().crew().kickoff(inputs=inputs)
    print(result.raw)
```

**Remote Entrypoint (research_crew.py):**
```python
@app.entrypoint
def agent_invocation(payload, context):
    user_message = payload.get("prompt", "Default Topic")
    research_crew_instance = ResearchCrew()
    crew = research_crew_instance.crew()
    result = crew.kickoff(inputs={'topic': user_message})
    return {"result": result.raw}
```

**Differences:**
- Local: Direct function call
- Remote: Decorator-based, payload/context parameters
- Remote: Returns structured response

### 7.3 Configuration Phase

**Using Starter Toolkit:**

```python
from bedrock_agentcore_starter_toolkit import Runtime

agentcore_runtime = Runtime()
response = agentcore_runtime.configure(
    entrypoint="research_crew/research_crew.py",
    auto_create_execution_role=True,
    auto_create_ecr=True,
    region=region,
    agent_name="research_crew_getting_started"
)
```

**What Configure Does:**
1. Generates Dockerfile
2. Creates `.bedrock_agentcore.yaml` config
3. Sets up execution role (if auto_create_execution_role=True)
4. Prepares ECR repository (if auto_create_ecr=True)

### 7.4 Launch Phase


**Deployment Process:**

```python
launch_result = agentcore_runtime.launch()
```

**Launch Workflow:**
1. **Build Docker Image:** Package application code
2. **Push to ECR:** Upload container image
3. **Create Runtime:** Provision AgentCore runtime
4. **Deploy Endpoint:** Make agent accessible

**Launch Result Contains:**
- `agent_arn`: Runtime ARN for invocation
- `agent_id`: Unique identifier
- `ecr_uri`: Container image location

### 7.5 Status Monitoring

**Polling Pattern:**

```python
import time
status_response = agentcore_runtime.status()
status = status_response.endpoint['status']
end_status = ['READY', 'CREATE_FAILED', 'DELETE_FAILED', 'UPDATE_FAILED']

while status not in end_status:
    time.sleep(10)
    status_response = agentcore_runtime.status()
    status = status_response.endpoint['status']
    print(status)
```

**Status States:**
- `CREATING`: Initial deployment in progress
- `READY`: Runtime ready for invocations
- `CREATE_FAILED`: Deployment failed
- `UPDATING`: Configuration update in progress
- `DELETE_FAILED`: Cleanup failed

### 7.6 Invocation Pattern

**Using boto3 Client:**

```python
from botocore.config import Config

# Configure for long-running operations
config = Config(
    retries={'max_attempts': 10, 'mode': 'adaptive'},
    connect_timeout=600,
    read_timeout=3000
)

agentcore_client = boto3.client(
    'bedrock-agentcore',
    region_name=region,
    config=config
)

boto3_response = agentcore_client.invoke_agent_runtime(
    agentRuntimeArn=agent_arn,
    qualifier="DEFAULT",
    payload=json.dumps({"prompt": "Artificial Intelligence in Healthcare"})
)

response_body = boto3_response['response'].read()
response_data = json.loads(response_body)
```

**Configuration Rationale:**
- **Increased Retries:** Handles transient failures
- **Long Timeouts:** Accommodates multi-agent processing
- **Adaptive Mode:** Intelligent retry backoff

---

## 8. Deployment Architecture

### 8.1 Component Overview

```
┌─────────────────────────────────────────────────────────┐
│                    AWS Cloud                            │
│                                                         │
│  ┌──────────────────────────────────────────────────┐  │
│  │         Amazon Bedrock AgentCore Runtime         │  │
│  │                                                  │  │
│  │  ┌────────────────────────────────────────────┐ │  │
│  │  │         Docker Container                   │ │  │
│  │  │                                            │ │  │
│  │  │  ┌──────────────┐    ┌──────────────┐    │ │  │
│  │  │  │ Researcher   │───▶│   Analyst    │    │ │  │
│  │  │  │   Agent      │    │    Agent     │    │ │  │
│  │  │  │              │    │              │    │ │  │
│  │  │  │ + SearchTool │    │              │    │ │  │
│  │  │  └──────────────┘    └──────────────┘    │ │  │
│  │  │                                            │ │  │
│  │  │         CrewAI Framework                   │ │  │
│  │  └────────────────────────────────────────────┘ │  │
│  │                                                  │  │
│  └──────────────────────────────────────────────────┘  │
│                       │                                 │
│                       ▼                                 │
│  ┌──────────────────────────────────────────────────┐  │
│  │         Amazon Bedrock (Claude Haiku 4.5)        │  │
│  └──────────────────────────────────────────────────┘  │
│                                                         │
│  ┌──────────────────────────────────────────────────┐  │
│  │    Amazon ECR (Container Registry)               │  │
│  └──────────────────────────────────────────────────┘  │
│                                                         │
│  ┌──────────────────────────────────────────────────┐  │
│  │    IAM Execution Role                            │  │
│  └──────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────┘
         ▲                              │
         │                              ▼
    [Client Invocation]         [Web Search Results]
   (boto3/SDK/API)              (DuckDuckGo)
```

### 8.2 Infrastructure Components

**1. Amazon ECR (Elastic Container Registry)**
- Stores Docker container images
- Versioning and image management
- Secure image storage with encryption

**2. Amazon Bedrock AgentCore Runtime**
- Hosts containerized agent application
- Manages scaling and availability
- Provides invocation endpoint

**3. Amazon Bedrock (LLM Service)**
- Provides Claude Haiku 4.5 model
- Handles model inference
- Serverless, fully managed

**4. IAM Execution Role**
- Permissions for Bedrock model access
- ECR image pull permissions
- CloudWatch logging permissions

### 8.3 Network Flow

**Invocation Flow:**
```
1. Client → AgentCore Runtime (boto3/HTTPS)
2. Runtime → Docker Container (internal)
3. Container → CrewAI Framework (internal)
4. CrewAI → Bedrock Model (AWS API)
5. Researcher → DuckDuckGo (HTTPS)
6. Results flow back through stack
```

### 8.4 Security Architecture

**IAM Permissions Required:**

```json
{
  "Effect": "Allow",
  "Action": [
    "bedrock:InvokeModel",
    "bedrock:InvokeModelWithResponseStream"
  ],
  "Resource": "arn:aws:bedrock:*::foundation-model/anthropic.claude-*"
}
```

**ECR Access:**
```json
{
  "Effect": "Allow",
  "Action": [
    "ecr:GetDownloadUrlForLayer",
    "ecr:BatchGetImage",
    "ecr:BatchCheckLayerAvailability"
  ],
  "Resource": "arn:aws:ecr:region:account:repository/*"
}
```

### 8.5 Scaling Characteristics

**Automatic Scaling:**
- AgentCore handles container scaling
- Bedrock models scale automatically
- No manual capacity planning

**Performance Considerations:**
- Cold starts for container initialization
- LLM inference latency (typically 2-10s)
- Sequential processing increases total time
- Network latency for external tool calls

### 8.6 Dependencies

**Python Packages (from pyproject.toml):**
```toml
dependencies = [
    "crewai[tools]",
    "langchain-community",
    "ddgs",
    "crewai",
    "aiohttp",
    "duckduckgo_search",
    "bedrock-agentcore",
    "bedrock-agentcore-starter-toolkit==0.1.1"
]
```

**External Services:**
- Amazon Bedrock (LLM)
- DuckDuckGo Search API
- Amazon ECR
- AWS IAM

### 8.7 Lifecycle Management

**Cleanup Process:**

```python
# Delete runtime
agentcore_control_client.delete_agent_runtime(
    agentRuntimeId=launch_result.agent_id
)

# Delete ECR repository
ecr_client.delete_repository(
    repositoryName=launch_result.ecr_uri.split('/')[1],
    force=True
)
```

**Resource Management:**
- Runtimes can be deleted when not needed
- ECR images persist unless explicitly deleted
- IAM roles should be managed separately

---

## 9. Code References

### 9.1 File Structure

```
04-crewai-with-bedrock-model/
├── runtime-with-crewai-and-bedrock-models.ipynb  # Main tutorial
├── pyproject.toml                                 # Dependencies
└── research_crew/
    ├── __init__.py
    ├── requirements.txt                           # Runtime dependencies
    ├── crew.py                                    # Agent definitions
    ├── research_crew.py                           # Remote entrypoint
    ├── main.py                                    # Local entrypoint
    └── config/
        ├── agents.yaml                            # Agent configurations
        └── tasks.yaml                             # Task definitions
```

### 9.2 Key Code Sections

**Notebook Cell 7 - Crew Definition:**
- Defines ResearchCrew class with @CrewBase decorator
- Implements researcher and analyst agents
- Defines research_task and analysis_task
- Creates crew with sequential process

**Notebook Cell 5 - Agent Configurations:**
- YAML definitions for agent roles, goals, backstories
- LLM model specifications
- Parameterized with {topic} variable

**Notebook Cell 6 - Task Configurations:**
- Detailed task descriptions and requirements
- Expected output specifications
- Context dependencies between tasks

**Notebook Cell 12 - Runtime Entrypoint:**
- BedrockAgentCoreApp initialization
- @app.entrypoint decorator usage
- Payload extraction and error handling
- Synchronous crew kickoff

**Notebook Cell 15 - Configuration:**
- Runtime configuration with starter toolkit
- Automatic role and ECR creation
- Entrypoint specification

**Notebook Cell 17 - Launch:**
- Deployment to AgentCore runtime
- Docker build and ECR push
- Runtime provisioning

**Notebook Cell 22 - Invocation:**
- boto3 client configuration for long operations
- invoke_agent_runtime API call
- Response parsing

### 9.3 Notebook Structure Summary

The notebook follows a clear progression:

1. **Setup** (Cells 0-2): Introduction and dependency installation
2. **Local Development** (Cells 3-10): Create and test locally
3. **Runtime Preparation** (Cells 11-14): Adapt for AgentCore
4. **Deployment** (Cells 15-19): Configure, launch, monitor
5. **Invocation** (Cells 20-22): Test deployed runtime
6. **Cleanup** (Cells 23-26): Resource cleanup

---

## Conclusion

### Architecture Strengths

1. **Clear Separation of Concerns:** Distinct agent roles and responsibilities
2. **Scalable Design:** Leverages managed services (Bedrock, AgentCore)
3. **Flexible Tool Integration:** Easy to swap or extend tools
4. **Sequential Workflow:** Predictable execution flow
5. **Production-Ready:** Containerized, monitored, and managed

### Use Cases

This architecture is well-suited for:
- **Research and Analysis:** Information gathering and synthesis
- **Content Generation:** Reports, summaries, documentation
- **Multi-Step Processing:** Tasks requiring sequential operations
- **External Data Integration:** Web search, APIs, databases

### Extension Opportunities

1. **Additional Agents:** Add editors, validators, or specialized researchers
2. **Parallel Processing:** Switch from sequential to parallel for independent tasks
3. **Advanced Tools:** Integrate databases, APIs, or custom services
4. **Streaming Responses:** Implement real-time output streaming
5. **Memory Systems:** Add conversation history or knowledge bases

### Best Practices Demonstrated

- **Configuration as Code:** YAML-based agent and task definitions
- **Error Handling:** Try-catch blocks and graceful degradation
- **Timeout Configuration:** Appropriate for long-running operations
- **Resource Cleanup:** Proper lifecycle management
- **Verbose Logging:** Enabled for debugging and monitoring

---

## Additional Resources

- **CrewAI Documentation:** https://docs.crewai.com/
- **Amazon Bedrock AgentCore:** AWS Documentation
- **Langchain Community Tools:** https://python.langchain.com/docs/integrations/tools/
- **Tutorial Location:** `01-tutorials/01-AgentCore-runtime/01-hosting-agent/04-crewai-with-bedrock-model/`

---

*Document Version: 1.0*  
*Analysis Date: 2025*  
*Framework: CrewAI with Amazon Bedrock AgentCore Runtime*

