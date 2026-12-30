import { useState, type KeyboardEvent } from "react";

const MAX_CHARS = 2000;

export function Composer({
  streaming,
  onSend,
  onStop,
}: {
  streaming: boolean;
  onSend: (text: string) => void;
  onStop: () => void;
}) {
  const [value, setValue] = useState("");

  const submit = () => {
    const text = value.trim();
    if (!text || streaming) return;
    onSend(text);
    setValue("");
  };

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    // Enter sends, Shift+Enter breaks the line, and Enter that merely confirms an IME candidate does neither.
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      submit();
    }
  };

  return (
    <form
      className="composer"
      onSubmit={(event) => {
        event.preventDefault();
        submit();
      }}
    >
      <textarea
        value={value}
        rows={2}
        maxLength={MAX_CHARS}
        placeholder="问一个知识库里的问题。Enter 发送，Shift+Enter 换行"
        onChange={(event) => setValue(event.target.value)}
        onKeyDown={onKeyDown}
      />
      <div className="composer__row">
        <span className="composer__hint">{value.length > MAX_CHARS - 200 ? `${value.length} / ${MAX_CHARS}` : ""}</span>
        {streaming ? (
          <button type="button" className="btn btn--stop" onClick={onStop}>
            停止
          </button>
        ) : (
          <button type="submit" className="btn btn--send" disabled={!value.trim()}>
            发送
          </button>
        )}
      </div>
    </form>
  );
}
