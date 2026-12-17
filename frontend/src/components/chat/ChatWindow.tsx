import { useEffect, useRef } from "react";
import type { ActiveCite, Agent, ChatMessage } from "../../types";
import Message from "./Message";

interface Props {
    messages: ChatMessage[];
    status: string | null;
    active: ActiveCite | null;
    agents: Agent[];
    agent: string;
    onAgent: (name: string) => void;
    onCite: (msgId: string, sourceIndex: number) => void;
}

// * Display the welcome screen or the active conversation.
export default function ChatWindow({
    messages,
    status,
    active,
    agents,
    agent,
    onAgent,
    onCite,    
}: Props) {
    const endRef = useRef<HTMLDivElement>(null);

    // * Scroll to the latest conversation content when messages or status change.
    useEffect(() => {
        endRef.current?.scrollIntoView({ block: "end"});
    }, [messages, status]);

    if (messages.length === 0) {
        return (
            <section className="chat-window">
                <div className="chat-window__inner welcome">
                    <h2>How can I assist you today?</h2>

                    <p>
                        Ask your question. Answers come from your indexed documents.
                    </p>

                    <div className="agent-list">
                        {agents.map((a) => (
                            <button
                            key={a.name}
                            type="button"
                            className={`agent ${a.name === agent ? "is-on" : ""}`}
                            onClick={() => onAgent(a.name)}
                            >
                                <span className="agent__name">{a.name}</span>
                                <span className="agent__desc">{a.desc}</span>
                            </button>
                        ))}
                    </div>
                </div>
            </section>
        );
    }

    return (
        <section className="chat-window" aria-live="polite">
            <div className="chat-window__inner">
                {messages.map((m) => (
                    <Message
                    key={m.id}
                    {...m}
                    activeCite={
                        active?.msgId === m.id ? active.sourceIndex : null
                    }
                    onCite={(sourceIndex) => onCite(m.id, sourceIndex)}
                    />
                ))}

                {status && <div className="status-line">{status}</div>}
                
                <div ref={endRef} />
            </div>
        </section>
    );
}