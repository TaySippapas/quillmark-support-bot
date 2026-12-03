import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AnswerText } from "./AnswerText";

beforeEach(() => {
  // Reduced motion: the whole answer shows at once instead of being typed out frame by frame
  vi.stubGlobal("matchMedia", (query: string) => ({ matches: query.includes("reduce"), media: query }));
  return () => vi.unstubAllGlobals();
});

describe("AnswerText", () => {
  it("turns policy, incident and case citations into buttons that open them", async () => {
    const onCite = vi.fn();
    render(<AnswerText text="Fee is $29 [POL-ACC-02], see [INC-2026-03] and [QM-C-000123]." typing={false}
                       onCite={onCite} />);

    await userEvent.click(await screen.findByRole("button", { name: "POL-ACC-02" }));
    expect(onCite).toHaveBeenCalledWith("POL-ACC-02");
    expect(screen.getByRole("button", { name: "INC-2026-03" })).toBeDefined();
    expect(screen.getByRole("button", { name: "QM-C-000123" })).toBeDefined();
  });

  it("shows [case records] as a label, not a button", async () => {
    render(<AnswerText text="57 cases [case records]." typing={false} onCite={vi.fn()} />);

    expect(await screen.findByText("case records")).toHaveProperty("tagName", "SPAN");
    expect(screen.queryByRole("button")).toBeNull();
  });

  it("leaves text that only looks like a citation alone", async () => {
    render(<AnswerText text="Ask about [POL-ACC] or [something else]." typing={false} onCite={vi.fn()} />);

    expect(await screen.findByText(/Ask about/)).toHaveProperty("textContent", "Ask about [POL-ACC] or [something else].");
    expect(screen.queryByRole("button")).toBeNull();
  });

  it("opens ordinary links in a new tab", async () => {
    render(<AnswerText text="See [our site](https://example.com)." typing={false} onCite={vi.fn()} />);

    const link = await screen.findByRole("link", { name: "our site" });
    expect(link.getAttribute("target")).toBe("_blank");
    expect(link.getAttribute("rel")).toBe("noreferrer");
  });
});
