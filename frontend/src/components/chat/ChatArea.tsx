function ChatArea(){

    return(

        <main className="chat-area">
            <header className="chat-header">
                <div>
                    <h1>Knowledge Assistant</h1>
                    <p>Ask questions about your knowledge base</p>
                </div>
            </header>

            <section className="chat-content" aria-label="Chat conversation">
                <div className="welcome-message">
                    <h2>Welcome to Knowledge Desk</h2>
                    <p>
                        Ask a question and get answers based on your documents.
                    </p>
                </div>
            </section>

            <form className="chat-composer">
                <textarea
                    placeholder="Ask a question..."
                    arial-label="Your question"
                    rows={2}
                    />

                <button type="submit">Send</button>
            </form>
        </main>
    )
}


export default ChatArea