export type Role = "user" | "ai";

export interface Source {
    source_index: number;
    document_id: string;
    source: string;
    passage: string;
    page: number | null;
    section: string | null;
    quote: string | null;
}

export interface ChatMessage {
    id: string;
    role: Role;
    content: string;
    sources?: Source[];
    time?: string;
}

export interface Agent {
    name: string;
    desc: string;
}

export interface RagResponse {
    answer: string;
    sources: Source[];
}

export interface ActiveCite {
    msgId: string;
    sourceIndex: number;
}
