// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** The few DOM calls React needs to mount and update a tree without a browser. Import before react-dom/client. */
export class SmallNode {
  childNodes: SmallNode[] = [];
  parentNode: SmallNode | null = null;
  ownerDocument: SmallNode | null = null;
  namespaceURI = "http://www.w3.org/1999/xhtml";
  style: Record<string, unknown> = { setProperty() {} };
  nodeValue = "";
  private readonly attributes = new Map<string, string>();
  readonly nodeType: number;
  readonly nodeName: string;

  constructor(nodeType: number, nodeName: string) {
    this.nodeType = nodeType;
    this.nodeName = nodeName;
  }
  get tagName() {
    return this.nodeName.toUpperCase();
  }
  get firstChild(): SmallNode | null {
    return this.childNodes[0] ?? null;
  }
  get lastChild(): SmallNode | null {
    return this.childNodes.at(-1) ?? null;
  }
  get nextSibling(): SmallNode | null {
    const siblings = this.parentNode?.childNodes ?? [];
    return siblings[siblings.indexOf(this) + 1] ?? null;
  }
  get textContent(): string {
    if (this.nodeType === 3) return this.nodeValue;
    return this.childNodes.map((child) => child.textContent).join("");
  }
  set textContent(value: string) {
    this.childNodes = [];
    if (value) this.appendChild(create(3, "#text", value));
  }
  get html(): string {
    if (this.nodeType === 3) return this.nodeValue;
    const style = Object.entries(this.style).filter(([name]) => name !== "setProperty");
    const attributes = [...this.attributes, ...style].sort().map(([name, value]) => ` ${name}="${value}"`);
    const inner = this.childNodes.map((child) => child.html).join("");
    return `<${this.nodeName}${attributes.join("")}>${inner}</${this.nodeName}>`;
  }
  appendChild(child: SmallNode) {
    return this.insertBefore(child, null);
  }
  insertBefore(child: SmallNode, before: SmallNode | null) {
    child.parentNode?.removeChild(child);
    const index = before ? this.childNodes.indexOf(before) : this.childNodes.length;
    this.childNodes.splice(index, 0, child);
    child.parentNode = this;
    return child;
  }
  removeChild(child: SmallNode) {
    this.childNodes.splice(this.childNodes.indexOf(child), 1);
    child.parentNode = null;
    return child;
  }
  setAttribute(name: string, value: unknown) {
    this.attributes.set(name, String(value));
  }
  removeAttribute(name: string) {
    this.attributes.delete(name);
  }
  addEventListener() {}
  removeEventListener() {}
}

const document = Object.assign(new SmallNode(9, "#document"), {
  createElement: (name: string) => create(1, name),
  createElementNS: (_namespace: string, name: string) => create(1, name),
  createTextNode: (value: string) => create(3, "#text", value),
  createComment: () => create(8, "#comment"),
  activeElement: null,
  defaultView: null as unknown,
});

function create(nodeType: number, nodeName: string, value = ""): SmallNode {
  const node = new SmallNode(nodeType, nodeName);
  node.ownerDocument = document;
  node.nodeValue = value;
  return node;
}

const window = {
  document,
  addEventListener() {},
  removeEventListener() {},
  HTMLIFrameElement: class {},
};
document.defaultView = window;
Object.assign(globalThis, { window, document, IS_REACT_ACT_ENVIRONMENT: true });

export const createContainer = () => create(1, "div");
