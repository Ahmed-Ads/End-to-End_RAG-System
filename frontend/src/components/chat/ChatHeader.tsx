interface Props {
    title: string;
    docsCount: number | null;
    onToggleSidebar: () => void;
}

// * Display the chat title, document count, and sidebar toggle.
export default function ChatHeader({
    title,
    docsCount,
    onToggleSidebar,
}: Props) {
    return (
        <header className="chat-header">
            <button
                type="button"
                className="menu-btn"
                onClick={onToggleSidebar}
                aria-label="Toggle sidebar"
            >
                Menu
            </button>
            <h1>{title}</h1>

            {docsCount !== null && (
            <span>
                {docsCount} {docsCount === 1 ? "document" : "documents"}
            </span>
            )}
        </header>
    );
}