const categories = [
    'Sales',
    'Marketing',
    'Negotiation',
    'Customer support',
]

const recentChats = [
    'Understanding RAG',
    'Machine Learning Basics',
    'Vector Databases',
]


// Render application's navigation sidebar.
function Sidebar() {

    return (

        <aside className="sidebar">
            <div className="sidebar-brand">
                <h2> Knowledge Desk</h2>
            </div>

            <button type="button" className="new-chat-button">
                + New chat
            </button>

            <button type="button" className="search-button">
                <span>⌕</span>
                Search
                <span className="search-shortcut">Ctrl K</span>
            </button>

            <nav className="sidebar-navigation" aria-label="Main navigation">
                <div className="sidebar-section">
                    <p className="sidebar-section-title">Categories</p>

                    {categories.map((category) => (
                        <button
                            type="button"
                            className="sidebar-nav-item"
                            key={category}
                        >
                            <span className="nav-dot" />
                            {category}
                        </button>
                    ))}
                </div>
                
                <div className="sidebar-section recent-section">
                    <p className="side-bar-section-title">Recent chats</p>

                    {recentChats.map((chat, index) => (
                        <button
                        type="button"
                        className={`sidebar-nav-item ${index === 0 ? 'active' : ''}`}
                        key={chat}
                    >

                        <span className="chat-icon">◷</span>
                        <span className="chat-title">{chat}</span>
                    </button>
                    ))}
                </div>
            </nav>

            <div className="sidebar-profile">
                <div className="profile-avatar">AI</div>
                <div className="profile-info">
                    <strong>My Account</strong>
                    <span>Personal workspace</span>
                </div>
                
                <button
                type="button"
                className="profile-menu"
                aria-label="Account options"
                >
                    ...
                </button>
            </div>
        </aside>
    )
}

export default Sidebar