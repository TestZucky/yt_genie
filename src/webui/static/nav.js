const NAV_STORAGE_KEY = "yt-toolkit-active-view";

const navItems = document.querySelectorAll(".nav-item");
const serviceViews = document.querySelectorAll(".service-view");

function activateView(viewName) {
  navItems.forEach((btn) => btn.classList.toggle("active", btn.dataset.view === viewName));
  serviceViews.forEach((section) => section.classList.toggle("active", section.id === `view-${viewName}`));
}

navItems.forEach((btn) => {
  btn.addEventListener("click", () => {
    const viewName = btn.dataset.view;
    localStorage.setItem(NAV_STORAGE_KEY, viewName);
    activateView(viewName);
  });
});

const savedView = localStorage.getItem(NAV_STORAGE_KEY);
if (savedView && document.getElementById(`view-${savedView}`)) {
  activateView(savedView);
}
