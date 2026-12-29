import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App.js";
import { watchFaults } from "./log.js";
import { start } from "./state.js";
import { Safe } from "./Trouble.js";
import "./styles.css";

watchFaults();
start();

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <Safe><App /></Safe>
  </StrictMode>,
);
