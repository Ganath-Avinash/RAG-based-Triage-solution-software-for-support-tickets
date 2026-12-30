// The four calls the page makes. See the API section of ui/README.md.
export class ApiError extends Error {}

async function call(path, body) {
  let res;
  try {
    res = await fetch(path, body && {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
  } catch {
    throw new ApiError("The page can't reach the agent. Check that python code/server.py is still running, then try again.");
  }
  const data = await res.json().catch(() => null);
  if (!res.ok || data === null) {
    const d = data && (data.detail || data.error);
    const why = typeof d === "string" ? d : Array.isArray(d) ? d.map((x) => x.msg).join("; ") : `error ${res.status}`;
    throw new ApiError(`The agent could not finish this ticket (${why}). Try again, or look at the window where the server is running for details.`);
  }
  return data;
}

export const health = () => call("/api/health");
export const samples = () => call("/api/samples");
export const evals = () => call("/api/evals");
export const triage = (ticket, retriever, extra = {}) => call("/api/triage", {
  issue: ticket.issue, subject: ticket.subject || "", company: ticket.company || null, retriever, ...extra,
});
