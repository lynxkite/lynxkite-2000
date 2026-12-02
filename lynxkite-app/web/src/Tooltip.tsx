import { useMemo } from "react";

export default function Tooltip(props: any) {
  const content = useMemo(() => {
    if (!props.doc) return null;
    return props.doc.map && typeof props.doc.map === "function"
      ? props.doc.map((section: any) => (section.kind === "text" ? section.value : "")).join("\n")
      : String(props.doc);
  }, [props.doc]);

  if (!content) return props.children;

  return (
    <div
      data-tooltip-id="tooltip-global"
      data-tooltip-delay-show={1000}
      data-tooltip-content={content}
      data-tooltip-hidden={props.disabled}
    >
      {props.children}
    </div>
  );
}
