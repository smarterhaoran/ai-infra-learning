const search = document.querySelector("#search");
const empty = document.querySelector("#empty");
const groups = [...document.querySelectorAll("#weeks details")].map(group => ({
  group,
  title: group.querySelector("summary").textContent.toLowerCase(),
  rows: [...group.querySelectorAll("li")],
  initiallyOpen: group.open,
}));

search.addEventListener("input", () => {
  const query = search.value.trim().toLowerCase();
  let total = 0;
  for (const { group, title, rows, initiallyOpen } of groups) {
    let matches = 0;
    for (const row of rows) {
      row.hidden = !title.includes(query) && !row.textContent.toLowerCase().includes(query);
      if (!row.hidden) matches++;
    }
    group.hidden = matches === 0;
    group.open = Boolean(query) || initiallyOpen;
    total += matches;
  }
  empty.hidden = total !== 0;
});
