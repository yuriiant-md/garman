"use strict";

// An answer as the farmer reads it (#62, #67): its points as numbered rows, the clauses and
// articles as marks, the sums in hryvnias marked, and what follows «Детальніше:» folded.
// Built from nodes: the model's text goes on the page as text only, never as HTML.
// Loaded before app.js, which calls renderAnswer.

// one capture group, its parts non-capturing, so split() keeps the marks at the odd places:
// **bold**, «п. 6.1» or «Ст. 625», a sum such as «9 400 грн/т», «−125 000 грн» or «1,2 млн грн».
// No lookbehind: Safari before 16.4 cannot parse one, and answer.js would not load at all
const MARKS = /(\*\*[^*\n]+\*\*|(?:[пП]|[сС]т)\.\s?\d+(?:[.-]\d+)*|[−-]?(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?)\s?(?:тис\.\s?|млн\s?)?грн(?:\/т)?)/;
// the bullets are those src/agents/brief.py counts as points (BULLETS)
const LIST_ITEM = /^\s*(?:([-–*•])|(\d+)[.)])\s+(.*)$/;
// the line after which an answer's details begin (#62): the prompt writes it, the service's
// length check (src/agents/brief.py) stops there; the page folds what follows
const DETAILS_MARKER = "Детальніше:";
const DETAILS_LINE = new RegExp(`^[ \\t]*${DETAILS_MARKER}`, "m");
const DETAILS_LABEL = "Детальніше";

function renderAnswer(box, text) {
  const found = DETAILS_LINE.exec(text);
  const rest = found === null ? "" : text.slice(found.index + found[0].length);
  // no fold until something stands under the marker: a streamed answer may stop right at it
  if (rest.trim() === "") {
    box.replaceChildren(...blocksOf(found === null ? text : text.slice(0, found.index)));
    return;
  }
  // the answer is drawn anew with each streamed piece: a fold the farmer opened stays open
  const details = document.createElement("details");
  details.className = "answer__details";
  details.open = box.querySelector(".answer__details")?.open ?? false;
  const summary = document.createElement("summary");
  summary.className = "answer__more";
  summary.textContent = DETAILS_LABEL;
  details.append(summary, ...blocksOf(rest));
  box.replaceChildren(...blocksOf(text.slice(0, found.index)), details);
}

function blocksOf(text) {
  const blocks = [];
  let list = null;
  for (const line of text.split("\n")) {
    if (line.trim() === "") {
      continue; // a blank line between two points keeps them in one numbered list
    }
    const item = line.match(LIST_ITEM);
    if (item) {
      const kind = item[2] ? "OL" : "UL";
      if (list === null || list.tagName !== kind) {
        list = document.createElement(kind.toLowerCase());
        blocks.push(list);
      }
      list.append(inline("li", item[3]));
      continue;
    }
    list = null;
    blocks.push(inline("p", line.replace(/^#+\s*/, "")));
  }
  return blocks;
}

function inline(tag, text) {
  const element = document.createElement(tag);
  text.split(MARKS).forEach((part, index) => {
    if (part === "") {
      return;
    }
    if (index % 2 === 0) {
      element.append(part); // a string: appended as a text node
      return;
    }
    element.append(markOf(part));
  });
  return element;
}

function markOf(part) {
  if (part.startsWith("**")) {
    const bold = document.createElement("strong");
    bold.textContent = part.slice(2, -2);
    return bold;
  }
  const mark = document.createElement("span");
  mark.className = part.includes("грн") ? "mark mark--sum" : "mark mark--cite";
  mark.textContent = part;
  return mark;
}
