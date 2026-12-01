import React from "react";
import { BrowserRouter as Router, Routes, Route } from "react-router-dom";
import HomePage from "./pages/HomePage/HomePage";
import ModelEvaluation from "./components/Evaluation/ModelEvaluation";
import AdvancedAnalytics from "./pages/AdvancedAnalytics";
import DatasetAnalysis from "./pages/DatasetAnalysis";
import ModelsPage from "./pages/ModelsPage";

const App = () => {
  return (
    <Router>
      <Routes>
        <Route path="/" element={<HomePage />} />
        <Route path="/model-evaluation" element={<ModelEvaluation />} />
        <Route path="/analytics" element={<AdvancedAnalytics />} />
        <Route path="/dataset" element={<DatasetAnalysis />} />
        <Route path="/models" element={<ModelsPage />} />
      </Routes>
    </Router>
  );
};

export default App;
