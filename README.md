# Support agent with memory and refund approval

FDE learning, Level 3, Module 10, Topic 10.1: Memory & Human-in-the-Loop.

A LangGraph support supervisor that remembers customers between conversations and
cannot pay a refund until a person approves it. A waiting refund survives a restart.

## Results

| Requirement | Result | Evidence |
|---|---|---|
| No refund without approval | Met | Demo steps 2-7; tests under "No refund without approval" |
| Resumes after a restart | Met | Every demo step is a new process; tests under "Resumes after a restart" |
| Recalls the customer | Met | Demo steps 8-9; tests under "Memory" |

See the [recorded demo output](docs/demo-output.txt), run live with Domo AI as the language model.

## Run it

Needs Python 3.12. The first run downloads a small embedding model from Hugging Face.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python demo.py
.venv\Scripts\python -m pytest
```

No API key is needed. To use Domo AI to understand messages, copy `.env.example` to `.env`
and fill in your Domo URL and API key. If a Domo call fails, the agent prints a
warning and uses the offline rules for that step.

### Chat in your browser

```powershell
.venv\Scripts\python -m support_agent serve
```

This opens a chat page at http://127.0.0.1:8765, on this computer only. Chat as a customer on the
left. The right side shows what the agent remembers about you, and the refunds waiting for approval,
which you can approve or reject as staff. Click **New chat** to check that it remembers you.
Press Ctrl+C in the terminal to stop it.

To try it from the command line instead:

```powershell
.venv\Scripts\python -m support_agent chat --customer C001 --thread t1 "Refund ORD-1001 please"
.venv\Scripts\python -m support_agent pending
.venv\Scripts\python -m support_agent approve t1 --by "Your Name"
.venv\Scripts\python -m support_agent refunds
```

Sample orders: `ORD-1001` and `ORD-1002` belong to `C001`; `ORD-2001` belongs to `C002`.

## How it works

```mermaid
flowchart LR
    M[Customer message] --> R[Recall memory] --> S{Supervisor}
    S --> O[Order agent]
    S --> G[General agent]
    S --> F[Refund agent: check order and amount]
    F --> A[/PAUSE: human approval/]
    A -- approve --> I[Issue refund]
    A -- reject --> D[Decline]
```

| Topic | Where | How |
|---|---|---|
| Checkpointing state | [service.py](support_agent/service.py) | `SqliteSaver` saves the conversation after each graph step |
| Long-term semantic memory | [memory.py](support_agent/memory.py) | `SqliteStore` finds facts by meaning, separately for each customer |
| Interrupting a graph | [graph.py](support_agent/graph.py) | `interrupt()` in the `approval` node stops the run |
| Manual approval | [service.py](support_agent/service.py) | `decide()` resumes it with `Command(resume=...)` |

### Why a refund cannot slip through

- The language model only interprets messages. Plain code checks the order, the amount and the approval.
- A customer typing "approved" in chat has no effect. Approval is a separate staff action.
- The [ledger](support_agent/ledger.py) itself refuses a refund with no named approver or above the amount paid.
- Each refund has an ID saved before the pause, so a crash after payment does not pay twice.

## Limits

- The Topic 9.2 supervisor was not available here, so this repository includes a small one.
- Orders and refunds are sample data in SQLite. No payment system is connected.
- The reviewer's name is typed in, not verified. Production needs a login and a reviewer role.
- SQLite suits one machine. Several servers would need a shared database such as Postgres.
- With Domo AI on, customer messages and recalled facts are sent to your Domo instance.
