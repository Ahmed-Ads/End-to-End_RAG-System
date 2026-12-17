import type { ChatMessage, Source } from "../../types";

interface ParagraphProps {
    text: string;
    activeCite: number | null;
    sourceIndexes: number[];
    onCite: (sourceIndex: number) => void;
}

// * Render a paragraph and turn valid source citations into clickable buttons.

function Paragraph({
    text,
    activeCite,
    sourceIndexes,
    onCite,
}: ParagraphProps) {
    return (
        <p dir="auto">
            {text.split(/(\[\d+\])/g).map((part, i) => {
                const match = part.match(/^\[(\d+)\]$/);

                if (!match) return part;

                const sourceIndex = Number(match[1]);

                if (!sourceIndexes.includes(sourceIndex)) {
                        return part;
                }

                return (
                    <button
                        key={i}
                        type="button"
                        className={`cite ${
                            activeCite === sourceIndex ? "is-on" : ""
                        }`}
                        onClick={() => onCite(sourceIndex)}
                        aria-label={`Open source ${sourceIndex}`}
                        >
                            {sourceIndex}
                        </button>
                );
            })}
        </p> 
    );
}

interface MessageProps extends ChatMessage {
    activeCite: number | null;
    onCite: (sourceIndex: number) => void;
}


// * Render a user or AI message with its citations and source references.

export default function Message({
    role,
    content,
    sources = [],
    time,
    activeCite,
    onCite,
}: MessageProps) {
    const sourceIndexes = sources.map(
        (source: Source) => source.source_index,
    );

    if (role === "user") {
        return (
            <article className="msg msg--user">
                <div dir="auto">{content}</div>
            </article>
        );
    }

    return (
        <article className="msg msg--ai">
            <div className="msg__text">
                {content.split("\n\n").map((paragraph, i) => (
                    <Paragraph
                    key={i}
                    text={paragraph}
                    activeCite={activeCite}
                    sourceIndexes={sourceIndexes}
                    onCite={onCite}
                    />
                ))}
            </div>

            {sources.length > 0 && (
                <ol className="notes">
                    {sources.map((source) => {
                        const location = 
                        source.page !== null
                        ? `p. ${source.page}`
                        : source.section;

                    return (
                        <li key={source.source_index}>
                            <button
                            type="button"
                            className={
                                activeCite === source.source_index ? "is-on" : ""
                            }
                            onClick={() => onCite(source.source_index)}
                            >
                                {source.source}
                                {location ? `, ${location}` : ""}
                            </button>
                        </li>
                    );
                    })}
                </ol>
            )}

            <div className="msg__foot">
                <span>{time}</span>
                <button
                type="button"
                onClick={() => {
                    void navigator.clipboard?.writeText(content);
                }}
                >
                    Copy
                </button>
            </div>
        </article>
    );
}