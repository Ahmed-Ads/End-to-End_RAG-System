import { useEffect, useRef, useState } from "react";
import type { KeyboardEvent } from "react";
import { Arrow, Clip, Mic } from "../ui/Icons";

interface Props {
    disabled: boolean;
    onSend: (text: string) => void;
}

// * Provide a text input for composing and sending RAG questions.

export default function ChatInput({ disabled, onSend }: Props) {
    const [value, setValue] = useState("");
    const ref = useRef<HTMLTextAreaElement>(null);


    // * Adjust the textarea height to fit its content, up to 160 pixels.

    useEffect(() => {
        const el = ref.current;

        if(!el) return;

        el.style.height = "auto";
        el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
    }, [value]);

        // * Validate and send the question, then clear the input.
        const submit = () => {
            const text = value.trim();

            if(!text || disabled) return;

            onSend(text);
            setValue("");
        };

        // * Send on Enter while preserving new lines with Shift + Enter.
        const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
            if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                submit();
            }
        };
        
        return (
            <div className="composer">
                <div className="composer__box">
                    <button
                    type="button"
                    className="tool"
                    aria-label="Attach a file"
                    title="File attachments are not available yet"
                    disabled
                    >
                        <Clip />
                    </button>

                    <textarea 
                        ref={ref}
                        rows={1}
                        dir="auto"
                        value={value}
                        disabled={disabled}
                        placeholder="Ask a question about your documents..."
                        onChange={(e) => setValue(e.target.value)}
                        onKeyDown={handleKeyDown}
                    />

                    <button
                    type="button"
                    className="tool"
                    aria-label="Dictate"
                    title="Voice input is not available yet"
                    disabled
                    >
                        <Mic />
                    </button>

                    <button
                    type="button"
                    className="send"
                    onClick={submit}
                    disabled={disabled || !value.trim()}
                    aria-label="send"
                    >
                        <Arrow />
                    </button>
                </div>
            </div>
        );
}