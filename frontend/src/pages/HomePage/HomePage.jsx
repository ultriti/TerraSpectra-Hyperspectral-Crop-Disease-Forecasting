import React from "react";
import Sidebar from "../../components/App_Components/Sidebar";
import Dashboard from "../Dashboard";

const HomePage = () => {
  return (
    <div className="flex flex-row min-h-screen bg-slate-50">
      <div className="sidebarFrame">
        <Sidebar />
      </div>
      <div className="mainFrame bg-slate-50 flex flex-col overflow-y-auto">
        <Dashboard />
      </div>
    </div>
  );
};

export default HomePage;
