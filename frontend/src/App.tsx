import { useState } from "react";
import type { ActiveCite, Agent, ChatMessage } from "./types";
import { askRag } from "./api";

import ChatHeader from "./components/chat/ChatHeader";
import ChatWindow from "./components/chat/ChatWindow";
import ChatInput from "./components/chat/ChatInput";
import {
    Cap,
    Folder,
    Plus,
    Sliders,
} from "./components/ui/Icons";

import "./App.css"

const LEARNING_MODES: Agent[] = [
  {
    name: "Python Tutor",
    desc: "Learn Python concepts step by step.",
  },
  {
    name: "Problem Solver",
    desc: "Get hints and understand problem-solving approaches.",
  },
  {
    name: "Code Reviewer",
    desc: "Understand mistakes and improve your code.",
  },
  {
    name: "Project Mentor",
    desc: "Build projects and develop your programming skills.",
  },
];

// * Return the current time in a readable format.
const getCurrentTime = () => 
  new Date().toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit"
  });

// * Generate a unique identifier for a chat message.
const generateId = () => crypto.randomUUID();

export default function App() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [status, setStatus] = useState<string | null>(null);
  const [agent, setAgent] = useState<string>(LEARNING_MODES[0].name);
  const [active, setActive] = useState<ActiveCite | null>(null);
  const [menu, setMenu] = useState(false);

  const source = active
  ? messages
      .find((message) => message.id === active.msgId)
      ?.sources?.find(
        (item) => item.source_index === active.sourceIndex,
      )
  : undefined;

// * Send a question to the RAG API and append its answer to the conversation.

const send = async (text: string) => {
  setMessages((current) => [
    ...current,
    {
      id: generateId(),
      role: "user",
      content: text,
    },
  ]);

  setActive(null);
  setStatus("Buddy is thinking...");

  try {
    const { answer, sources } = await askRag(text);

    setMessages((current) => [
      ...current,
      {
        id: generateId(),
        role: "ai",
        content: answer,
        sources,
        time: getCurrentTime(),
      },
    ]);
  } catch (error) {
    setMessages((current) => [
      ...current,
      {
        id: generateId(),
        role: "ai",
        content:
            error instanceof Error
                ? error.message
                : "Something went wrong. Please try again.",
        time: getCurrentTime(),
      },
    ]);
  } finally {
    setStatus(null);
  }
};

// * Start a new conversation and clear the selected source.
const newChat = () => {
  if (status !==null) return;

  setMessages([]);
  setActive(null);
};

return (
  <div className={`app ${source ? "has-source" : ""}`}>
    <aside className={`sidebar ${menu ? "is-open" : ""}`}>
      <div className="sidebar__brand">
        <Cap />
        <span>Buddy - AI-Mentor</span>
      </div>

      <button
      type="button"
      className="new-chat"
      onClick={newChat}
      disabled={status !== null}
      >
        New Learning Session
        <Plus width={16} height={16} />
      </button>

      <div className="side-scroll">
        <h3>Learning Modes</h3>

        {LEARNING_MODES.map((item) => (
          <button
            key={item.name}
            type="button"
            className={`side-item ${
                item.name === agent ? "is-active" : ""
              }`}
              onClick={() => setAgent(item.name)}
            >
              <Folder width={16} height={16} />
              <span>{item.name}</span>
              </button>
        ))}
      </div>
      
      <div className="sidebar__user">
        My Learning Profile
        <Sliders width={16} height={16} />
      </div>
    </aside>
    {menu && (
      <button
        type="button"
        className="sidebar-overlay"
        aria-label="Close sidebar"
        onClick={() => setMenu(false)}
        />
    )}

    <main className="main">
      <ChatHeader
        title={messages[0]?.content.slice(0, 70) || "New learning session"}
        docsCount={null}
        onToggleSidebar={() => setMenu((current) => !current)}
        />
        <ChatWindow
          messages={messages}
          status={status}
          active={active}
          agents={LEARNING_MODES}
          agent={agent}
          onAgent={setAgent}
          onCite={(msgId, sourceIndex) =>
          setActive({ msgId, sourceIndex })
          }
        />

        <ChatInput
          disabled={status !== null}
          onSend={send}
        />
    </main>

    {source && (
      <aside className="source-panel">
        <div className="source-panel__head">
          <strong>Source</strong>

          <button
            type="button"
            onClick={() => setActive(null)}
            aria-label="Close source panel"
          >
            Close
          </button>
        </div>

        <div className="source-panel__body">
          <h2>{source.source}</h2>

          <p className="meta">
            {source.page !== null
            ? `Page ${source.page}`
            :  source.section ?? "Location unavailable"}
          </p>

          <div className="passage" dir="auto">
            {source.quote &&
            source.passage.includes(source.quote) ?
          (source.passage.split(source.quote).map((part, index, parts) => (
            <span key={index}>
              {part}
              {index < parts.length - 1 && (
                <mark>{source.quote}</mark>
              )}
            </span>
          ))
        ) : (
          source.passage
        )}
          </div>
        </div>
      </aside>
  
      )}
    </div>
  );
}