import type { RagResponse, Source } from "./types";

const API_BASE_URL = 
    import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

// * Check whether a value is a non-null JavaScript object.
function isRecord(value: unknown): value is Record<string, unknown> {
    return typeof value === "object" && value !== null && !Array.isArray(value);
}

// * Validate a source received from the backend.
function isSource(value: unknown): value is Source {
    if (!isRecord(value)) return false;

    return (
        Number.isInteger(value.source_index) && 
        (value.source_index as number) > 0 &&
        typeof value.document_id === "string" &&
        typeof value.source === "string" &&
        typeof value.passage === "string" &&
        (value.page === null ||
            (Number.isInteger(value.page) && (value.page as number) >=1)) &&
        (value.section === null || typeof value.section === "string") &&
        (value.quote === null || typeof value.quote === "string")
    );
}

// * Validate the complete response received from the backend.
function isRagResponse(value: unknown): value is RagResponse {
    return (
    isRecord(value) &&
    typeof value.answer === "string" &&
    Array.isArray(value.sources) &&
    value.sources.every(isSource)
    );
}

// * Send a question to the RAG API and return its answer and sources.
export async function askRag(question: string): Promise<RagResponse> {
    if (!question.trim()) {
        throw new Error("Question cannot be empty.");
    }
    


    const controller = new AbortController();

    const timeoutId = setTimeout(() => {
        controller.abort();
    }, 60_000);

    let response: Response;

    try {
        response = await fetch(`${API_BASE_URL}/chat`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify({
                query: question,
            }),
            signal: controller.signal,
        });
    } catch (error) {
        if (error instanceof Error && error.name === "AbortError") {
            throw new Error(
                "The request timed out. Please try again."
            );
        }

        throw new Error(
            "Unable to connect to the server. Check your connection and try again."
        );
    } finally {
        clearTimeout(timeoutId);
    }

    if (!response.ok) {
        if (response.status === 503) {
            throw new Error(
                "The chat service is temporarily unavailable. Please try again shortly."
            );
        }

        throw new Error(
            `Chat API request failed with status ${response.status}.`
        );
    }

    const data: unknown = await response.json();

    if (!isRagResponse(data)) {
        throw new Error("The server returned an invalid response format.");
    }

    return data;
}