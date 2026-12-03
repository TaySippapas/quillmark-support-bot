import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { Composer } from "./Composer";

function setup(props: { ready?: boolean; busy?: boolean } = {}) {
  const onSend = vi.fn();
  const onStop = vi.fn();
  render(<Composer ready={props.ready ?? true} busy={props.busy ?? false} onSend={onSend} onStop={onStop} />);
  return { onSend, onStop, box: screen.getByRole("textbox", { name: "Your question" }) };
}

describe("Composer", () => {
  it("sends the trimmed question on Enter and clears the box", async () => {
    const { onSend, box } = setup();
    await userEvent.type(box, "  How many fraud cases?  {Enter}");

    expect(onSend).toHaveBeenCalledWith("How many fraud cases?");
    expect(box).toHaveProperty("value", "");
  });

  it("adds a new line on Shift+Enter instead of sending", async () => {
    const { onSend, box } = setup();
    await userEvent.type(box, "First line{Shift>}{Enter}{/Shift}second line");

    expect(onSend).not.toHaveBeenCalled();
    expect(box).toHaveProperty("value", "First line\nsecond line");
  });

  it("doesn't send a blank question", async () => {
    const { onSend, box } = setup();
    await userEvent.type(box, "   {Enter}");

    expect(onSend).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Send" })).toHaveProperty("disabled", true);
  });

  it("offers Stop instead of Send while an answer is being written", async () => {
    const { onSend, onStop, box } = setup({ busy: true });
    expect(screen.queryByRole("button", { name: "Send" })).toBeNull();

    await userEvent.click(screen.getByRole("button", { name: "Stop the answer" }));
    expect(onStop).toHaveBeenCalledOnce();

    await userEvent.type(box, "Another question{Enter}");
    expect(onSend).not.toHaveBeenCalled();
  });

  it("is disabled until the model is ready", () => {
    const { box } = setup({ ready: false });
    expect(box).toHaveProperty("disabled", true);
    expect(box.getAttribute("placeholder")).toMatch(/starting up/i);
  });
});
