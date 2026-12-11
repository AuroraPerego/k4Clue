// SPDX-License-Identifier: Apache-2.0
#include "ClueVertexing.h"
#include "GaudiKernel/MsgStream.h"
#include "edm4hep/CalorimeterHit.h"
#include "edm4hep/Cluster.h"
#include <TMatrixDSym.h>
#include <TMatrixDSymEigen.h>
#include <TVector3.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <set>
#include <utility>
#include <vector>

DECLARE_COMPONENT(CLUEVertexing)

namespace {
using PFO = edm4hep::ReconstructedParticle;
constexpr double c = 299.792458;
constexpr double pion = 0.13957;
constexpr float missing = -99.f;
using Key = std::pair<std::uint64_t, int>;
template<class T> Key key(const T& obj) {
  const auto id = obj.getObjectID();
  return {id.collectionID, id.index};
}
template<class T> TVector3 xyz(const T& p) { return {p.x, p.y, p.z}; }
bool finite(const TVector3& p) {
  return std::isfinite(p.X()) && std::isfinite(p.Y()) && std::isfinite(p.Z());
}
bool validTime(double t) { return std::isfinite(t) && t > -90.; }
bool neutral(const PFO& p) { return std::abs(p.getCharge()) < 1e-6f; }

struct Hit { TVector3 position; double time; };
std::vector<Hit> pooledHits(const PFO& p) {
  std::set<Key> seen;
  std::vector<Hit> hits;
  for (const auto& cl : p.getClusters()) {
    if (!cl.isAvailable()) continue;
    for (const auto& h : cl.getHits()) {
      if (!h.isAvailable()) continue;
      const auto pos = xyz(h.getPosition());
      if (finite(pos) && seen.insert(key(h)).second)
        hits.push_back({pos, h.getTime()});
    }
  }
  return hits;
}
struct Axis { TVector3 p, u; };
std::optional<Axis> makeAxis(const PFO& p) {
  const auto hits = pooledHits(p);
  if (hits.size() < 3) return {};
  TVector3 mean;
  for (const auto& h : hits) mean += h.position;
  mean *= 1. / hits.size();
  TMatrixDSym cov(3);
  cov.Zero();
  for (const auto& h : hits) {
    const auto d = h.position - mean;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) cov(i,j) += d[i]*d[j];
  }
  const TMatrixDSymEigen eig(cov);
  const auto e = eig.GetEigenValues();
  const auto q = eig.GetEigenVectors();
  int k = 0;
  for (int i = 1; i < 3; ++i) if (e[i] > e[k]) k = i;
  if (!(e[k] > 0) || e[k] - std::max(e[(k+1)%3], e[(k+2)%3]) < 1e-6*e[k])
    return {};
  return Axis{mean, TVector3(q(0,k), q(1,k), q(2,k)).Unit()};
}
struct Fit { TVector3 pos; std::vector<PFO> used; double rms = 0.; };
std::optional<Fit> fitNeutralVertex(const std::vector<PFO>& candidates) {
  Fit fit;
  std::vector<Axis> axes;
  std::set<Key> seen;
  TMatrixDSym A(3);
  A.Zero();
  TVector3 b;
  for (const auto& p : candidates) {
    if (!seen.insert(key(p)).second) continue;
    const auto axis = makeAxis(p);
    if (!axis) continue;
    const auto& [x,u] = *axis;
    axes.push_back(*axis);
    fit.used.push_back(p);
    b += x - u*u.Dot(x);
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) A(i,j) += (i == j ? 1. : 0.) - u[i]*u[j];
  }
  if (axes.size() < 2) return {};
  const TMatrixDSymEigen eig(A);
  const auto l = eig.GetEigenValues();
  const auto q = eig.GetEigenVectors();
  if (!(std::min({l[0],l[1],l[2]}) > 1e-4*std::max({l[0],l[1],l[2]}))) return {};
  for (int i = 0; i < 3; ++i) {
    const TVector3 u(q(0,i), q(1,i), q(2,i));
    fit.pos += u*(u.Dot(b)/l[i]);
  }
  if (!finite(fit.pos)) return {};
  for (const auto& a : axes) fit.rms += (fit.pos-a.p).Cross(a.u).Mag2();
  fit.rms = std::sqrt(fit.rms/axes.size());
  return fit;
}

// Keep the existing approximate shortest-arc charged-track model.
std::optional<double> helixLength(const edm4hep::TrackState& ts, const TVector3& target) {
  const auto ref = xyz(ts.referencePoint);
  if (std::abs(ts.omega) < 1e-9) {
    const auto d = (target - ref).Mag();
    if (std::isfinite(d)) return d;
    return {};
  }
  const double r = 1./std::abs(ts.omega);
  const double x = ref.X() + (ts.D0+r)*std::sin(ts.phi);
  const double y = ref.Y() - (ts.D0+r)*std::cos(ts.phi);
  const double phi = std::remainder(std::atan2(target.Y()-y, target.X()-x) -
      std::atan2(ref.Y()-y, ref.X()-x), 2.*std::numbers::pi);
  const double d = std::abs(phi/ts.omega)*std::hypot(1., static_cast<double>(ts.tanLambda));
  if (std::isfinite(d)) return d;
  return {};
}
float transverseMomentum(const edm4hep::TrackState& ts) {
  if (!std::isfinite(ts.omega) || std::abs(ts.omega) < 1e-9) return missing;
  return std::abs(3e-4 * 2.0 / ts.omega);
}
} // namespace

CLUEVertexing::~CLUEVertexing() = default;

StatusCode CLUEVertexing::initialize() {
  if (Gaudi::Algorithm::initialize().isFailure()) return StatusCode::FAILURE;
  m_ths = service("THistSvc", true);
  if (!m_ths) return StatusCode::FAILURE;
  t_vertices = new TTree("vertices", "vertices ntuple");
  if (m_ths->regTree("/rec/vertices", t_vertices).isFailure()) {
    error() << "Could not register vertices tree" << endmsg;
    return StatusCode::FAILURE;
  }
  t_particles = new TTree("particles", "particles ntuple");
  if (m_ths->regTree("/rec/particles", t_particles).isFailure()) {
    error() << "Could not register particles tree" << endmsg;
    return StatusCode::FAILURE;
  }
  t_clusters = new TTree("clusters", "clusters ntuple");
  if (m_ths->regTree("/rec/clusters", t_clusters).isFailure()) {
    error() << "Could not register clusters tree" << endmsg;
    return StatusCode::FAILURE;
  }
  t_tracks = new TTree("tracks", "tracks ntuple");
  if (m_ths->regTree("/rec/tracks", t_tracks).isFailure()) {
    error() << "Could not register tracks tree" << endmsg;
    return StatusCode::FAILURE;
  }
  initializeTrees();
  return StatusCode::SUCCESS;
}

void CLUEVertexing::operator()(const VertexColl& vertices, const PartColl& pfos) const {
  cleanTrees();
  std::set<Key> assigned;
  int trackIndex = 0, clusterIndex = 0;

  const auto fillParticle = [&](const PFO& p, int vertexIndex,
                                const std::optional<TVector3>& target) -> std::optional<float> {
    std::vector<int> tracks, clusters;
    std::optional<float> time;
    std::optional<edm4hep::TrackState> lastState;
    std::optional<float> vertexToLast;
    float trackBeta = 0.;
    float weightedTime = 0., sumWeight = 0.;

    const auto addTime = [&](float t, float sigma) {
      if (!std::isfinite(t)) return;
      const float w = 1. / (sigma * sigma);
      weightedTime += w * t;
      sumWeight += w;
    };
    const bool trackless = p.getTracks().empty();
    const bool photonModel = neutral(p) && trackless;
    if (!trackless && p.getTracks()[0].isAvailable()) {
      const auto track = p.getTracks()[0];
      const auto states = track.getTrackStates();
      const auto atIP = std::find_if(states.begin(), states.end(),
                                    [](const auto& st) { return st.location == 1; });
      const auto last = std::find_if(states.begin(), states.end(),
                                    [](const auto& st) { return st.location == 3; });
      const bool hasLast = last != states.end();
      const auto hits = track.getTrackerHits();
      const float raw = !hits.empty() && hits.back().isAvailable() ? hits.back().getTime() : missing;
      float beta = missing, path = missing;
      if (hasLast) {
        const auto pt = transverseMomentum(*last);
        if (pt > 0 && std::isfinite(last->tanLambda)) {
          const float mom = pt*std::hypot(1., static_cast<float>(last->tanLambda));
          if (std::isfinite(mom)) beta = mom/std::hypot(mom, pion);
        }
        if (target && beta > 0) {
          if (const auto length = helixLength(*last, *target)) {
            path = *length;
            lastState = *last;
            vertexToLast = *length;
            trackBeta = beta;

            if (validTime(raw))
              time = raw - *length / (beta * c);
          }
        }
      }
      trk_D0.push_back(hasLast ? last->D0 : missing);
      trk_phi.push_back(hasLast ? last->phi : missing);
      trk_omega.push_back(hasLast ? last->omega : missing);
      trk_Z0.push_back(hasLast ? last->Z0 : missing);
      trk_tanLambda.push_back(hasLast ? last->tanLambda : missing);
      trk_refX.push_back(hasLast ? last->referencePoint.x : missing);
      trk_refY.push_back(hasLast ? last->referencePoint.y : missing);
      trk_refZ.push_back(hasLast ? last->referencePoint.z : missing);
      trk_zip.push_back(atIP != states.end() ? atIP->Z0 : missing);
      trk_pt.push_back(atIP != states.end() ? transverseMomentum(*atIP) : missing);
      track_time.push_back(raw);
      track_t0.push_back(time.value_or(missing));
      if (time) addTime(*time, 0.03);
      track_path.push_back(path);
      track_beta.push_back(beta);
      tracks.push_back(trackIndex++);
    }

    if (target && photonModel) {
      double sum = 0.;
      unsigned n = 0;
      for (const auto& h : pooledHits(p)) {
        if (!validTime(h.time)) continue;
        sum += h.time - (h.position - *target).Mag()/c;
        ++n;
      }
      if (n) time = sum/n;
    }

    for (const auto& cl : p.getClusters()) {
      if (!cl.isAvailable()) continue;
      const auto pos = cl.getPosition();
      clus_energy.push_back(cl.getEnergy());
      clus_x.push_back(pos.x);
      clus_y.push_back(pos.y);
      clus_z.push_back(pos.z);
      std::vector<float> x, y, z, t;
      double sumT = 0., sumL = 0.;
      unsigned n = 0, nPath = 0;
      for (const auto& h : cl.getHits()) {
        if (!h.isAvailable()) continue;
        const auto hp = h.getPosition();
        x.push_back(hp.x); y.push_back(hp.y); z.push_back(hp.z); t.push_back(h.getTime());
        if (!validTime(h.getTime())) continue;
        sumT += h.getTime();
        ++n;
        if (target && photonModel && finite(xyz(hp))) {
          sumL += (xyz(hp) - *target).Mag();
          ++nPath;
        }
      }
      clus_time.push_back(n ? sumT/n : missing);
      float propPath = nPath ? sumL / nPath : missing;
      float propTime = nPath ? sumL / (nPath * c) : missing;

      if (lastState && vertexToLast && finite(xyz(pos))) {
        if (const auto lastToCluster = helixLength(*lastState, xyz(pos))) {
          propPath = *vertexToLast + *lastToCluster;
          propTime = propPath / (trackBeta * c);

          if (n)
            addTime(sumT / n - propTime, 0.10);  // ns; nominal cluster uncertainty
        }
      }

      clus_propPath.push_back(propPath);
      clus_propTime.push_back(propTime);
      clus_hits_x.push_back(std::move(x));
      clus_hits_y.push_back(std::move(y));
      clus_hits_z.push_back(std::move(z));
      clus_hits_time.push_back(std::move(t));
      clusters.push_back(clusterIndex++);
    }
    part_tracks.push_back(std::move(tracks));
    part_clusters.push_back(std::move(clusters));
    p_isVertexAssociated.push_back(vertexIndex >= 0);
    p_vertexIndex.push_back(vertexIndex);
    if (sumWeight > 0.)
      time = weightedTime / sumWeight;
    p_time.push_back(time.value_or(missing));
    return time;
  };

  const auto fillVertex = [&](const auto& particles, const TVector3& position, bool fitted) {
    const int vertexIndex = static_cast<int>(v_x.size());
    const std::optional<TVector3> target = finite(position) ? std::optional{position} : std::nullopt;
    std::vector<int> rows;
    double sum = 0.;
    unsigned n = 0;
    for (const auto& p : particles) {
      if (!p.isAvailable() || !assigned.insert(key(p)).second) continue;
      rows.push_back(static_cast<int>(p_time.size()));
      const auto time = fillParticle(p, vertexIndex, target);
      if (time && std::isfinite(*time)) { sum += *time; ++n; }
    }
    const double t = n ? sum/n : missing;
    v_x.push_back(position.X());
    v_y.push_back(position.Y());
    v_z.push_back(position.Z());
    v_time.push_back(t);
    v_timeErr.push_back(n ? 0.05/std::sqrt(n) : -1.);
    v_particles.push_back(std::move(rows));
    v_isNeutralFit.push_back(fitted);
    return n ? std::optional<double>{t} : std::nullopt;
  };

  for (const auto& v : vertices) {
    if (v.isAvailable()) fillVertex(v.getParticles(), xyz(v.getPosition()), false);
  }
  std::vector<PFO> candidates;
  for (const auto& p : pfos) {
    if (p.isAvailable() && !assigned.count(key(p)) && neutral(p) && p.getTracks().empty())
      candidates.push_back(p);
  }
  if (const auto fit = fitNeutralVertex(candidates)) {
    const auto time = fillVertex(fit->used, fit->pos, true);
    debug() << "Neutral fit residuals vs (0,0,0;0): dx=" << fit->pos.X()
            << " dy=" << fit->pos.Y() << " dz=" << fit->pos.Z()
            << " |dr|=" << fit->pos.Mag() << " mm; dt="
            << time.value_or(std::numeric_limits<double>::quiet_NaN())
            << " ns; axes=" << fit->used.size() << "; RMS axis DCA=" << fit->rms
            << " mm" << endmsg;
  }
  for (const auto& p : pfos) {
    if (p.isAvailable() && assigned.insert(key(p)).second)
      fillParticle(p, -1, std::nullopt);
  }
  t_vertices->Fill();
  t_particles->Fill();
  t_tracks->Fill();
  t_clusters->Fill();
}

void CLUEVertexing::initializeTrees() {
  t_vertices->Branch("x", &v_x);
  t_vertices->Branch("y", &v_y);
  t_vertices->Branch("z", &v_z);
  t_vertices->Branch("time", &v_time);
  t_vertices->Branch("timeErr", &v_timeErr);
  t_vertices->Branch("particles", &v_particles);
  t_vertices->Branch("isNeutralFit", &v_isNeutralFit);
  t_particles->Branch("tracks", &part_tracks);
  t_particles->Branch("clusters", &part_clusters);
  t_particles->Branch("hasVertex", &p_isVertexAssociated);
  t_particles->Branch("vertexIndex", &p_vertexIndex);
  t_particles->Branch("time", &p_time);
  t_tracks->Branch("time", &track_time);
  t_tracks->Branch("t0", &track_t0);
  t_tracks->Branch("path", &track_path);
  t_tracks->Branch("beta", &track_beta);
  t_tracks->Branch("trk_D0", &trk_D0);
  t_tracks->Branch("trk_phi", &trk_phi);
  t_tracks->Branch("trk_omega", &trk_omega);
  t_tracks->Branch("trk_Z0", &trk_Z0);
  t_tracks->Branch("trk_tanLambda", &trk_tanLambda);
  t_tracks->Branch("trk_refPointX", &trk_refX);
  t_tracks->Branch("trk_refPointY", &trk_refY);
  t_tracks->Branch("trk_refPointZ", &trk_refZ);
  t_tracks->Branch("zip", &trk_zip);
  t_tracks->Branch("pt", &trk_pt);
  t_clusters->Branch("energy", &clus_energy);
  t_clusters->Branch("x", &clus_x);
  t_clusters->Branch("y", &clus_y);
  t_clusters->Branch("z", &clus_z);
  t_clusters->Branch("time", &clus_time);
  t_clusters->Branch("propTime", &clus_propTime);
  t_clusters->Branch("propPath", &clus_propPath);
  t_clusters->Branch("hits_x", &clus_hits_x);
  t_clusters->Branch("hits_y", &clus_hits_y);
  t_clusters->Branch("hits_z", &clus_hits_z);
  t_clusters->Branch("hits_time", &clus_hits_time);
}

void CLUEVertexing::cleanTrees() const {
  v_x.clear();
  v_y.clear();
  v_z.clear();
  v_time.clear();
  v_timeErr.clear();
  v_particles.clear();
  v_isNeutralFit.clear();
  part_tracks.clear();
  part_clusters.clear();
  p_isVertexAssociated.clear();
  p_vertexIndex.clear();
  p_time.clear();
  track_time.clear();
  track_t0.clear();
  track_path.clear();
  track_beta.clear();
  trk_D0.clear();
  trk_phi.clear();
  trk_omega.clear();
  trk_Z0.clear();
  trk_tanLambda.clear();
  trk_refX.clear();
  trk_refY.clear();
  trk_refZ.clear();
  trk_zip.clear();
  trk_pt.clear();
  clus_energy.clear();
  clus_x.clear();
  clus_y.clear();
  clus_z.clear();
  clus_time.clear();
  clus_propTime.clear();
  clus_propPath.clear();
  clus_hits_x.clear();
  clus_hits_y.clear();
  clus_hits_z.clear();
  clus_hits_time.clear();
}

StatusCode CLUEVertexing::finalize() { return Gaudi::Algorithm::finalize(); }
