"use strict";

// The farmer's shelf beside the chat (#67): the contracts of the key's farmer, GET /contracts
// after signing in and again once an upload is filed. A click puts a contract's id into the
// question; nothing is sent. Loaded after app.js: it calls app.js's session, headers and
// refusal, and app.js calls loadShelf, clearShelf and UPLOAD_DONE_LINGER_MS.

const SVG_NS = "http://www.w3.org/2000/svg";
const DOCUMENT_ICON = "M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8zM14 3v5h5";
const UPLOAD_DONE_LINGER_MS = 4000; // a filed contract's card, then the list alone tells it

let chosenContract = null; // the contract the farmer picked on the shelf
let shelfRequest = 0; // the latest listing: an older reply that lands after it is dropped

function documentIcon() {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("width", "18");
  svg.setAttribute("height", "18");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(SVG_NS, "path");
  path.setAttribute("d", DOCUMENT_ICON);
  svg.append(path);
  return svg;
}

// "farmer_c" → "FC": the corner's avatar
function initialsOf(name) {
  return name
    .split(/[_\s-]+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((word) => word[0].toUpperCase())
    .join("");
}

function shelfItem(contract) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "shelf__item";
  button.dataset.contract = contract.contract_id;
  const name = document.createElement("span");
  name.className = "shelf__name";
  name.textContent = contract.contract_id;
  const clauses = document.createElement("span");
  clauses.className = "shelf__clauses";
  clauses.textContent = contract.note === null ? `${contract.clauses} п.` : "—";
  if (contract.note !== null) {
    button.title = contract.note;
  }
  button.append(documentIcon(), name, clauses);
  button.addEventListener("click", () => chooseContract(contract.contract_id));
  const item = document.createElement("li");
  item.append(button);
  return item;
}

function showShelf(shelf) {
  // a refresh keeps the keyboard where it was: on the same contract, if it is still there
  const focused = document.activeElement?.dataset?.contract ?? null;
  byId("me-name").textContent = shelf.farmer;
  byId("me-avatar").textContent = initialsOf(shelf.farmer);
  byId("shelf-count").textContent = String(shelf.contracts.length);
  byId("shelf-list").replaceChildren(...shelf.contracts.map(shelfItem));
  byId("shelf-empty").textContent = "Тут з'являться ваші договори.";
  byId("shelf-empty").hidden = shelf.contracts.length > 0;
  markChosen();
  if (focused !== null) {
    shelfButton(focused)?.focus();
  }
}

function shelfButton(contractId) {
  return [...byId("shelf-list").querySelectorAll(".shelf__item")].find(
    (button) => button.dataset.contract === contractId,
  );
}

function showShelfProblem(text) {
  byId("shelf-empty").textContent = text;
  byId("shelf-empty").hidden = false;
}

async function loadShelf() {
  const { signal } = session;
  shelfRequest += 1;
  const request = shelfRequest;
  const current = () => !signal.aborted && request === shelfRequest;
  try {
    const reply = await fetch(API.contracts, { headers: headers(), signal });
    if (!reply.ok) {
      const text = await refusal(reply, signal);
      if (current()) {
        showShelfProblem(text);
      }
      return;
    }
    const shelf = await readJson(reply);
    if (current()) {
      showShelf(shelf);
    }
  } catch (error) {
    if (current()) {
      showShelfProblem(failureText(error));
    }
  }
}

function markChosen() {
  for (const button of byId("shelf-list").querySelectorAll(".shelf__item")) {
    const chosen = button.dataset.contract === chosenContract;
    button.classList.toggle("is-chosen", chosen);
    button.setAttribute("aria-pressed", String(chosen));
  }
  byId("crumb-contract").textContent = chosenContract === null ? "" : ` · ${chosenContract}`;
  byId("question").placeholder =
    chosenContract === null ? "Запитайте про договір" : `Запитайте про ${chosenContract}`;
}

// an id as a whole word of the question: syn_1 is not in «syn_10» (ids are [a-z0-9_-])
function idPattern(contractId) {
  return new RegExp(`(^|[^a-z0-9_-])${contractId}(?![a-z0-9_-])`);
}

// the farmer picks a contract: its id goes into the question, in place of the one picked
// before, and nothing is sent
function chooseContract(contractId) {
  const before = chosenContract;
  chosenContract = contractId;
  markChosen();
  const box = byId("question");
  if (box.value.trim() === "") {
    box.value = `Договір ${contractId}: `;
  } else if (before !== null && idPattern(before).test(box.value)) {
    box.value = box.value.replace(idPattern(before), `$1${contractId}`);
  } else if (!idPattern(contractId).test(box.value)) {
    box.value = `${box.value.trimEnd()} ${contractId}`;
  }
  box.focus();
  box.setSelectionRange(box.value.length, box.value.length);
  fitComposer();
  refreshSend();
}

function clearShelf() {
  chosenContract = null;
  shelfRequest += 1; // a listing still on its way belongs to the farmer who left
  byId("shelf-list").replaceChildren();
  byId("shelf-count").textContent = "";
  byId("uploads").replaceChildren();
  byId("shelf-empty").hidden = true;
  byId("me-name").textContent = "Господарство";
  byId("me-avatar").textContent = "";
  markChosen();
}
