import React, { useState, useEffect, useCallback } from "react";
import "@/App.css";
import { BrowserRouter, Routes, Route, NavLink } from "react-router-dom";
import axios from "axios";
import { AreaChart, Area, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, LineChart, Line } from "recharts";

const BACKEND_URL = process.env.REACT_APP_BACKEND_URL;
const API = `${BACKEND_URL}/api`;

// ─── Datos de estaciones de compresión del Magdalena Medio ───────────────────
const STATIONS = [
  { name: "Vasconia", lat: 5.918, lon: -74.475, type: "Compresión", operator: "TGI", status: "ALERTA", ch4_anomaly: 87.3 },
  { name: "Barrancabermeja", lat: 7.065, lon: -73.850, type: "Refinería", operator: "Ecopetrol", status: "NORMAL", ch4_anomaly: 12.1 },
  { name: "Sebastopol", lat: 5.820, lon: -74.180, type: "Compresión", operator: "TGI", status: "ALERTA", ch4_anomaly: 64.5 },
  { name: "Malena", lat: 6.490, lon: -74.405, type: "Compresión", operator: "TGI", status: "NORMAL", ch4_anomaly: 8.7 },
  { name: "Mariquita", lat: 5.204, lon: -74.895, type: "Compresión", operator: "TGI", status: "NORMAL", ch4_anomaly: 5.2 },
  { name: "Casabe", lat: 6.750, lon: -73.980, type: "Producción", operator: "Ecopetrol", status: "VIGILANCIA", ch4_anomaly: 31.8 },
  { name: "Norean", lat: 7.200, lon: -73.650, type: "Producción", operator: "Ecopetrol", status: "NORMAL", ch4_anomaly: 9.4 },
];

// ─── Datos de tendencia temporal (últimos 14 días) ───────────────────────────
const TREND_DATA = [
  { date: "04-Apr", ch4_mean: 1892, alerts: 0 },
  { date: "05-Apr", ch4_mean: 1901, alerts: 1 },
  { date: "06-Apr", ch4_mean: 1898, alerts: 0 },
  { date: "07-Apr", ch4_mean: 1915, alerts: 2 },
  { date: "08-Apr", ch4_mean: 1923, alerts: 1 },
  { date: "09-Apr", ch4_mean: 1908, alerts: 0 },
  { date: "10-Apr", ch4_mean: 1912, alerts: 1 },
  { date: "11-Apr", ch4_mean: 1935, alerts: 3 },
  { date: "12-Apr", ch4_mean: 1941, alerts: 2 },
  { date: "13-Apr", ch4_mean: 1928, alerts: 1 },
  { date: "14-Apr", ch4_mean: 1919, alerts: 0 },
  { date: "15-Apr", ch4_mean: 1945, alerts: 2 },
  { date: "16-Apr", ch4_mean: 1952, alerts: 3 },
  { date: "17-Apr", ch4_mean: 1961, alerts: 2 },
];

// ─── Componente: Tarjeta de estadística ─────────────────────────────────────
const StatCard = ({ title, value, unit, subtitle, color, icon }) => (
  <div className={`stat-card border-l-4 ${color}`}>
    <div className="stat-icon">{icon}</div>
    <div className="stat-content">
      <p className="stat-title">{title}</p>
      <p className="stat-value">{value} <span className="stat-unit">{unit}</span></p>
      <p className="stat-subtitle">{subtitle}</p>
    </div>
  </div>
);

// ─── Componente: Badge de estado ─────────────────────────────────────────────
const StatusBadge = ({ status }) => {
  const colors = {
    ALERTA: "badge-alert",
    VIGILANCIA: "badge-watch",
    NORMAL: "badge-normal",
  };
  return <span className={`badge ${colors[status] || "badge-normal"}`}>{status}</span>;
};

// ─── Componente: Mapa SVG del Magdalena Medio ────────────────────────────────
const MethaneSVGMap = ({ selectedStation, onSelectStation }) => {
  // Proyección simple: lat/lon a coordenadas SVG
  const project = (lat, lon) => {
    const latMin = 4.5, latMax = 8.5;
    const lonMin = -76.0, lonMax = -72.5;
    const x = ((lon - lonMin) / (lonMax - lonMin)) * 700 + 50;
    const y = ((latMax - lat) / (latMax - latMin)) * 380 + 50;
    return { x, y };
  };

  // Generar puntos de calor para el mapa
  const heatPoints = [];
  for (let lat = 4.6; lat < 8.5; lat += 0.15) {
    for (let lon = -75.8; lon < -72.6; lon += 0.15) {
      let intensity = 0.3 + Math.random() * 0.3;
      STATIONS.forEach(s => {
        const dist = Math.sqrt(Math.pow(lat - s.lat, 2) + Math.pow(lon - s.lon, 2));
        if (dist < 0.6) {
          intensity += (s.ch4_anomaly / 100) * Math.exp(-Math.pow(dist, 2) / 0.1);
        }
      });
      intensity = Math.min(intensity, 1.0);
      heatPoints.push({ lat, lon, intensity });
    }
  }

  const getColor = (intensity) => {
    if (intensity > 0.8) return "#ff1a1a";
    if (intensity > 0.6) return "#ff6600";
    if (intensity > 0.45) return "#ffaa00";
    if (intensity > 0.35) return "#ffdd00";
    return "#00cc44";
  };

  return (
    <div className="map-container">
      <div className="map-header">
        <h3>🛰️ Mapa de Concentración de Metano — Magdalena Medio</h3>
        <div className="map-legend">
          <span className="legend-item" style={{ color: "#00cc44" }}>● Normal (&lt;1900 ppb)</span>
          <span className="legend-item" style={{ color: "#ffdd00" }}>● Elevado (1900-1940)</span>
          <span className="legend-item" style={{ color: "#ff6600" }}>● Alto (1940-1980)</span>
          <span className="legend-item" style={{ color: "#ff1a1a" }}>● Crítico (&gt;1980 ppb)</span>
        </div>
      </div>
      <svg viewBox="0 0 800 480" className="methane-map">
        {/* Fondo */}
        <rect x="0" y="0" width="800" height="480" fill="#0a1628" />
        
        {/* Puntos de calor */}
        {heatPoints.map((pt, i) => {
          const { x, y } = project(pt.lat, pt.lon);
          return (
            <circle
              key={i}
              cx={x} cy={y} r={5}
              fill={getColor(pt.intensity)}
              opacity={0.6}
            />
          );
        })}

        {/* Río Magdalena (línea aproximada) */}
        <polyline
          points="350,420 360,380 355,340 365,300 370,260 360,220 370,180 375,140 380,100"
          stroke="#4488ff"
          strokeWidth="3"
          fill="none"
          opacity="0.7"
        />
        <text x="385" y="270" fill="#4488ff" fontSize="11" opacity="0.8">Río Magdalena</text>

        {/* Estaciones */}
        {STATIONS.map((station, i) => {
          const { x, y } = project(station.lat, station.lon);
          const isSelected = selectedStation?.name === station.name;
          const color = station.status === "ALERTA" ? "#ff3333" : station.status === "VIGILANCIA" ? "#ffaa00" : "#00cc66";
          return (
            <g key={i} onClick={() => onSelectStation(station)} style={{ cursor: "pointer" }}>
              {/* Pulso animado para alertas */}
              {station.status === "ALERTA" && (
                <circle cx={x} cy={y} r={isSelected ? 22 : 18} fill={color} opacity="0.2">
                  <animate attributeName="r" values={isSelected ? "18;26;18" : "14;22;14"} dur="1.5s" repeatCount="indefinite" />
                  <animate attributeName="opacity" values="0.3;0.1;0.3" dur="1.5s" repeatCount="indefinite" />
                </circle>
              )}
              <circle
                cx={x} cy={y}
                r={isSelected ? 10 : 7}
                fill={color}
                stroke={isSelected ? "#ffffff" : "#000000"}
                strokeWidth={isSelected ? 2.5 : 1.5}
              />
              <text
                x={x + 12} y={y + 4}
                fill="#ffffff"
                fontSize={isSelected ? "12" : "10"}
                fontWeight={isSelected ? "bold" : "normal"}
              >
                {station.name}
              </text>
              {station.status !== "NORMAL" && (
                <text x={x + 12} y={y + 16} fill={color} fontSize="9">
                  +{station.ch4_anomaly} ppb
                </text>
              )}
            </g>
          );
        })}

        {/* Escala */}
        <text x="20" y="460" fill="#888" fontSize="10">Fuente: Sentinel-5P TROPOMI | MetanoSRGAN Elite v2.1 | PSNR: 32.19 dB</text>
        <text x="20" y="30" fill="#aaa" fontSize="11">Colombia — Región Magdalena Medio | 17 Abril 2026</text>
      </svg>
    </div>
  );
};

// ─── Página: Dashboard Principal ─────────────────────────────────────────────
const Dashboard = () => {
  const [selectedStation, setSelectedStation] = useState(null);
  const [apiStatus, setApiStatus] = useState("Verificando...");
  const [lastUpdate] = useState("17 Abr 2026, 17:00 UTC");

  useEffect(() => {
    axios.get(`${API}/`).then(() => setApiStatus("✅ Online")).catch(() => setApiStatus("⚠️ Offline"));
  }, []);

  const alertStations = STATIONS.filter(s => s.status === "ALERTA");
  const watchStations = STATIONS.filter(s => s.status === "VIGILANCIA");

  return (
    <div className="dashboard">
      {/* Header */}
      <header className="dash-header">
        <div className="dash-title">
          <span className="dash-logo">🛰️</span>
          <div>
            <h1>MetanoSRGAN Elite</h1>
            <p>Sistema de Detección de Metano por Super-Resolución Satelital</p>
          </div>
        </div>
        <div className="dash-meta">
          <span className="meta-item">📡 Sentinel-5P TROPOMI</span>
          <span className="meta-item">🤖 PSNR: 32.19 dB</span>
          <span className="meta-item">🕐 {lastUpdate}</span>
          <span className="meta-item api-status">{apiStatus}</span>
        </div>
      </header>

      {/* Alertas activas */}
      {alertStations.length > 0 && (
        <div className="alert-banner">
          🚨 <strong>ALERTA ACTIVA:</strong> Anomalías de metano detectadas en{" "}
          {alertStations.map(s => s.name).join(", ")} — Posible fuga en infraestructura de gas.
          <span className="alert-action">Ver detalles ↓</span>
        </div>
      )}

      {/* Tarjetas de estadísticas */}
      <div className="stats-grid">
        <StatCard
          title="CH₄ Promedio Regional"
          value="1,911.6"
          unit="ppb"
          subtitle="↑ +12.3 ppb vs. semana anterior"
          color="border-blue-500"
          icon="📊"
        />
        <StatCard
          title="Puntos Analizados"
          value="982"
          unit="píxeles"
          subtitle="Sentinel-5P OFFL — 10 Abr 2026"
          color="border-green-500"
          icon="🗺️"
        />
        <StatCard
          title="Anomalías Detectadas"
          value={alertStations.length + watchStations.length}
          unit="estaciones"
          subtitle={`${alertStations.length} alertas críticas, ${watchStations.length} en vigilancia`}
          color="border-red-500"
          icon="⚠️"
        />
        <StatCard
          title="Modelo SRGAN"
          value="32.19"
          unit="dB PSNR"
          subtitle="best.pt — 100 épocas, Tesla T4"
          color="border-purple-500"
          icon="🤖"
        />
      </div>

      {/* Mapa + Panel lateral */}
      <div className="map-panel-grid">
        <MethaneSVGMap selectedStation={selectedStation} onSelectStation={setSelectedStation} />

        <div className="side-panel">
          {selectedStation ? (
            <div className="station-detail">
              <h3>📍 {selectedStation.name}</h3>
              <table className="detail-table">
                <tbody>
                  <tr><td>Tipo</td><td>{selectedStation.type}</td></tr>
                  <tr><td>Operador</td><td>{selectedStation.operator}</td></tr>
                  <tr><td>Coordenadas</td><td>{selectedStation.lat}°N, {selectedStation.lon}°W</td></tr>
                  <tr><td>Estado</td><td><StatusBadge status={selectedStation.status} /></td></tr>
                  <tr><td>Anomalía CH₄</td><td className={selectedStation.ch4_anomaly > 50 ? "text-red" : selectedStation.ch4_anomaly > 20 ? "text-yellow" : "text-green"}>+{selectedStation.ch4_anomaly} ppb</td></tr>
                </tbody>
              </table>
              {selectedStation.status === "ALERTA" && (
                <div className="alert-detail-box">
                  <p>⚠️ <strong>Anomalía significativa detectada.</strong></p>
                  <p>La concentración de CH₄ supera el umbral de alerta en +{selectedStation.ch4_anomaly} ppb. Se recomienda inspección física inmediata.</p>
                  <button className="btn-report">📄 Generar Reporte</button>
                </div>
              )}
              <button className="btn-close" onClick={() => setSelectedStation(null)}>✕ Cerrar</button>
            </div>
          ) : (
            <div className="stations-list">
              <h3>📋 Estaciones Monitoreadas</h3>
              {STATIONS.map((s, i) => (
                <div key={i} className="station-row" onClick={() => setSelectedStation(s)}>
                  <div className="station-row-info">
                    <span className="station-row-name">{s.name}</span>
                    <span className="station-row-op">{s.operator}</span>
                  </div>
                  <div className="station-row-right">
                    <span className={`anomaly-val ${s.ch4_anomaly > 50 ? "text-red" : s.ch4_anomaly > 20 ? "text-yellow" : "text-green"}`}>
                      +{s.ch4_anomaly} ppb
                    </span>
                    <StatusBadge status={s.status} />
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Gráficas de tendencia */}
      <div className="charts-grid">
        <div className="chart-card">
          <h3>📈 Tendencia CH₄ — Últimos 14 Días</h3>
          <ResponsiveContainer width="100%" height={200}>
            <AreaChart data={TREND_DATA}>
              <defs>
                <linearGradient id="ch4Gradient" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.4} />
                  <stop offset="95%" stopColor="#3b82f6" stopOpacity={0} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e3a5f" />
              <XAxis dataKey="date" stroke="#64748b" tick={{ fontSize: 11 }} />
              <YAxis domain={[1880, 1970]} stroke="#64748b" tick={{ fontSize: 11 }} />
              <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #1e3a5f", borderRadius: "8px" }} />
              <Area type="monotone" dataKey="ch4_mean" stroke="#3b82f6" fill="url(#ch4Gradient)" strokeWidth={2} name="CH₄ (ppb)" />
            </AreaChart>
          </ResponsiveContainer>
        </div>

        <div className="chart-card">
          <h3>🚨 Alertas por Día</h3>
          <ResponsiveContainer width="100%" height={200}>
            <BarChart data={TREND_DATA}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e3a5f" />
              <XAxis dataKey="date" stroke="#64748b" tick={{ fontSize: 11 }} />
              <YAxis stroke="#64748b" tick={{ fontSize: 11 }} />
              <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid #1e3a5f", borderRadius: "8px" }} />
              <Bar dataKey="alerts" fill="#ef4444" name="Alertas" radius={[3, 3, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
};

// ─── Página: Modelo de Negocio ────────────────────────────────────────────────
const BusinessPage = () => (
  <div className="page-content">
    <h2>💼 Modelo de Negocio — MetanoSRGAN Elite</h2>
    <p className="page-subtitle">Servicios de monitoreo satelital de emisiones de metano para la industria de oil & gas en Colombia</p>

    <div className="business-grid">
      <div className="business-card card-premium">
        <div className="card-icon">📄</div>
        <h3>Reporte de Auditoría</h3>
        <p className="price">$5M – $10M COP</p>
        <p className="price-sub">por reporte</p>
        <ul>
          <li>✅ Análisis de 1 mes de datos satelitales</li>
          <li>✅ Zona específica (50km de tubería)</li>
          <li>✅ Mapa de anomalías con coordenadas exactas</li>
          <li>✅ Informe ejecutivo para gerencia</li>
        </ul>
        <div className="card-cta">Producto de entrada</div>
      </div>

      <div className="business-card card-highlight">
        <div className="card-badge">⭐ MÁS VENDIDO</div>
        <div className="card-icon">📡</div>
        <h3>Monitoreo Trimestral</h3>
        <p className="price">$15M – $20M COP</p>
        <p className="price-sub">por trimestre</p>
        <ul>
          <li>✅ Reportes cada 15 días</li>
          <li>✅ Alertas automáticas por WhatsApp/Telegram</li>
          <li>✅ Dashboard web en tiempo real</li>
          <li>✅ Acceso a este panel de control</li>
        </ul>
        <div className="card-cta">Producto principal</div>
      </div>

      <div className="business-card card-emergency">
        <div className="card-icon">🚨</div>
        <h3>Detección de Emergencia</h3>
        <p className="price">$2M COP</p>
        <p className="price-sub">por evento</p>
        <ul>
          <li>✅ Análisis inmediato tras reporte de fuga</li>
          <li>✅ Localización del origen (&lt;100m precisión)</li>
          <li>✅ Entrega en 4 horas</li>
          <li>✅ Soporte técnico directo</li>
        </ul>
        <div className="card-cta">Producto de alto margen</div>
      </div>
    </div>

    <div className="roi-section">
      <h3>💰 Argumento de Venta: ROI para el Cliente</h3>
      <div className="roi-grid">
        <div className="roi-item">
          <span className="roi-label">Multa ambiental ANLA (promedio)</span>
          <span className="roi-value text-red">$500M+ COP</span>
        </div>
        <div className="roi-item">
          <span className="roi-label">Pérdida de gas por fuga (mensual)</span>
          <span className="roi-value text-red">$50M – $200M COP</span>
        </div>
        <div className="roi-item">
          <span className="roi-label">Costo monitoreo trimestral MetanoSRGAN</span>
          <span className="roi-value text-green">$15M – $20M COP</span>
        </div>
        <div className="roi-item">
          <span className="roi-label">ROI mínimo (evitar 1 multa)</span>
          <span className="roi-value text-green">25x – 33x</span>
        </div>
      </div>
    </div>

    <div className="clients-section">
      <h3>🎯 Clientes Objetivo</h3>
      <div className="clients-grid">
        {[
          { name: "Ecopetrol", desc: "Mayor empresa petrolera de Colombia. Operadora de Barrancabermeja y Casabe.", contact: "Gerencia de Sostenibilidad" },
          { name: "TGI", desc: "Transportadora de Gas Internacional. Operadora de Vasconia, Sebastopol, Malena y Mariquita.", contact: "Gerencia de Mantenimiento" },
          { name: "Promigas", desc: "Operadora de gasoductos en la costa atlántica.", contact: "Gerencia de Operaciones" },
          { name: "ANLA", desc: "Autoridad Nacional de Licencias Ambientales. Comprador institucional.", contact: "Dirección de Seguimiento" },
        ].map((c, i) => (
          <div key={i} className="client-card">
            <h4>{c.name}</h4>
            <p>{c.desc}</p>
            <p className="contact-label">Contacto: <strong>{c.contact}</strong></p>
          </div>
        ))}
      </div>
    </div>
  </div>
);

// ─── Página: Sobre el Modelo ──────────────────────────────────────────────────
const ModelPage = () => (
  <div className="page-content">
    <h2>🤖 Modelo MetanoSRGAN Elite v2.1</h2>
    <p className="page-subtitle">Arquitectura de Super-Resolución para detección de metano satelital</p>

    <div className="model-stats-grid">
      {[
        { label: "PSNR Alcanzado", value: "32.19 dB", icon: "📊" },
        { label: "Épocas de Entrenamiento", value: "100", icon: "🔄" },
        { label: "Líneas de Código", value: "6,689", icon: "💻" },
        { label: "Funciones de Pérdida", value: "12", icon: "📐" },
        { label: "Datos Reales Procesados", value: "4,714 pts", icon: "🛰️" },
        { label: "Factor de Super-Resolución", value: "8x (7km→875m)", icon: "🔍" },
      ].map((s, i) => (
        <div key={i} className="model-stat">
          <span className="model-stat-icon">{s.icon}</span>
          <span className="model-stat-value">{s.value}</span>
          <span className="model-stat-label">{s.label}</span>
        </div>
      ))}
    </div>

    <div className="arch-section">
      <h3>🏗️ Arquitectura del Modelo</h3>
      <div className="arch-grid">
        <div className="arch-card">
          <h4>Generador Híbrido</h4>
          <p>RRDB (16 bloques) + Swin Transformer (6 capas, 4 heads). 1.94M parámetros. Convierte imágenes de 8×8 px a 64×64 px.</p>
        </div>
        <div className="arch-card">
          <h4>Discriminador UNet</h4>
          <p>Evaluación per-pixel + Multi-Scale (3 escalas). Garantiza que las plumas generadas sean físicamente realistas.</p>
        </div>
        <div className="arch-card">
          <h4>Diffusion Refiner</h4>
          <p>Post-procesamiento GAN en 5-10 pasos. Elimina artefactos y mejora la nitidez de los bordes de las plumas.</p>
        </div>
        <div className="arch-card">
          <h4>Fusión Multi-Fuente</h4>
          <p>Combina Sentinel-5P CH₄ (7km) + Sentinel-2 RGB/NIR (10m) + Infraestructura + Viento mediante Cross-Modal Attention.</p>
        </div>
      </div>
    </div>

    <div className="advantage-section">
      <h3>🏆 Ventaja vs. Competencia</h3>
      <table className="comparison-table">
        <thead>
          <tr>
            <th>Capacidad</th>
            <th>NASA/TROPOMI</th>
            <th>GHGSat</th>
            <th>MetanoSRGAN Elite</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>Resolución espacial</td><td>7 km</td><td>25 m</td><td className="text-green">875 m (SR)</td></tr>
          <tr><td>Fusión con infraestructura</td><td className="text-red">No</td><td className="text-red">No</td><td className="text-green">Sí</td></tr>
          <tr><td>Rastreo hasta válvula</td><td className="text-red">No</td><td className="text-red">Parcial</td><td className="text-green">Sí (&lt;100m)</td></tr>
          <tr><td>Alertas automáticas</td><td className="text-red">No</td><td className="text-yellow">Sí (costoso)</td><td className="text-green">Sí (incluido)</td></tr>
          <tr><td>Cobertura Colombia</td><td className="text-yellow">Global</td><td className="text-red">Limitada</td><td className="text-green">Especializado</td></tr>
          <tr><td>Costo para cliente</td><td>Gratuito (sin soporte)</td><td className="text-red">$50K+ USD/año</td><td className="text-green">$15M–$80M COP/año</td></tr>
        </tbody>
      </table>
    </div>
  </div>
);

// ─── Navegación ───────────────────────────────────────────────────────────────
const Nav = () => (
  <nav className="main-nav">
    <NavLink to="/" end className={({ isActive }) => isActive ? "nav-link active" : "nav-link"}>
      🗺️ Dashboard
    </NavLink>
    <NavLink to="/modelo" className={({ isActive }) => isActive ? "nav-link active" : "nav-link"}>
      🤖 Modelo IA
    </NavLink>
    <NavLink to="/negocio" className={({ isActive }) => isActive ? "nav-link active" : "nav-link"}>
      💼 Negocio
    </NavLink>
  </nav>
);

// ─── App Principal ────────────────────────────────────────────────────────────
function App() {
  return (
    <div className="app-root">
      <BrowserRouter>
        <Nav />
        <main className="app-main">
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/modelo" element={<ModelPage />} />
            <Route path="/negocio" element={<BusinessPage />} />
          </Routes>
        </main>
        <footer className="app-footer">
          MetanoSRGAN Elite v2.1 — Desarrollado con Manus AI | Datos: Sentinel-5P TROPOMI (Copernicus) | Magdalena Medio, Colombia
        </footer>
      </BrowserRouter>
    </div>
  );
}

export default App;
