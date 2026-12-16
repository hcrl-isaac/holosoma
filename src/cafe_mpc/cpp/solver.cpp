#include "solver.hpp"

#include <omp.h>

#include <cmath>
#include <cstdio>
#include <stdexcept>

#include <pinocchio/algorithm/center-of-mass.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/algorithm/kinematics-derivatives.hpp>
#include <pinocchio/algorithm/kinematics.hpp>

namespace pin = pinocchio;

namespace cafe {

namespace {

constexpr double kGravity = 9.81;

// Relaxed log barrier on z > 0: value, first and second derivative.
struct BarrierValue {
  double b, db, ddb;
};

BarrierValue relaxed_barrier(double z, const Barrier &p) {
  if (z > p.delta)
    return {-p.eps * std::log(z), -p.eps / z, p.eps / (z * z)};
  const double r = (z - 2 * p.delta) / p.delta;
  return {p.eps * (0.5 * (r * r - 1) - std::log(p.delta)), p.eps * r / p.delta,
          p.eps / (p.delta * p.delta)};
}

// Rows c of c . f_local > 0: an inner friction pyramid, and the normal force
// itself.
Eigen::Matrix<double, 5, 3> pyramid(double friction) {
  const double mu = friction / std::sqrt(2.0);
  Eigen::Matrix<double, 5, 3> c;
  c << 0, 0, 1, 1, 0, mu, -1, 0, mu, 0, 1, mu, 0, -1, mu;
  return c;
}

double cone_multiplier(const Stage &s, int row, size_t contact) {
  return s.cone_mult.cols() > static_cast<Eigen::Index>(contact)
             ? s.cone_mult(row, static_cast<Eigen::Index>(contact))
             : 0.0;
}

} // namespace

Solver::Solver(std::shared_ptr<const Plant> p, Weights w, Options o)
    : plant(std::move(p)), weights(std::move(w)), options(o) {
  mass = pin::computeTotalMass(plant->model);
  if (weights.q.size() != plant->nv() || weights.v.size() != plant->nv() ||
      weights.u.size() != plant->nu())
    throw std::invalid_argument("weights do not match the plant");
  for (int i = 0; i < std::max(1, options.threads); ++i)
    work_.push_back(std::make_unique<Workspace>(*plant));
}

int Solver::nx(const Stage &s) const {
  return s.kind == StageKind::kCentroidal ? 9 : plant->nq() + plant->nv();
}
int Solver::ndx(const Stage &s) const {
  return s.kind == StageKind::kCentroidal ? 9 : plant->ndx();
}
int Solver::nu(const Stage &s) const {
  if (s.kind == StageKind::kWholeBody)
    return plant->nu();
  return s.kind == StageKind::kCentroidal
             ? 3 * static_cast<int>(s.active.size())
             : 0;
}

Vec Solver::integrate(const Stage &s, const Vec &x, const Vec &dx) const {
  if (s.kind == StageKind::kCentroidal)
    return x + dx;
  const int nq = plant->nq(), nv = plant->nv();
  Vec out(nq + nv), q(nq);
  pin::integrate(plant->model, x.head(nq), dx.head(nv), q);
  out << q, x.tail(nv) + dx.tail(nv);
  return out;
}

Vec Solver::difference(const Stage &s, const Vec &x0, const Vec &x1) const {
  if (s.kind == StageKind::kCentroidal)
    return x1 - x0;
  const int nq = plant->nq(), nv = plant->nv();
  Vec out(2 * nv), dq(nv);
  pin::difference(plant->model, x0.head(nq), x1.head(nq), dq);
  out << dq, x1.tail(nv) - x0.tail(nv);
  return out;
}

void Solver::eval_whole_body(Workspace &w, const Stage &s, const Stage *next,
                             const Vec &x, const Vec &u, Node &n,
                             bool diff) const {
  const Plant &p = *plant;
  const auto &m = p.model;
  const int nq = p.nq(), nv = p.nv(), nu = next ? p.nu() : 0, nj = p.nu();
  const Vec q = x.head(nq), v = x.tail(nv);
  const double dt = s.dt;
  if (diff) {
    n.lx.setZero(2 * nv), n.lxx.setZero(2 * nv, 2 * nv);
    n.lu.setZero(nu), n.luu.setZero(nu, nu), n.lux.setZero(nu, 2 * nv);
  }

  if (next) {
    forward(p, w, q, v, u, s.active);
    Vec vnext = v + dt * w.a, qnext(nq);
    const Vec step = dt * vnext;
    pin::integrate(m, q, step, qnext);
    if (diff) {
      forward_diff(p, w, q, v);
      // Pinocchio writes only the joint blocks of these
      Mat Jq = Mat::Zero(nv, nv), Jv = Mat::Zero(nv, nv), dv(nv, 2 * nv + nu);
      dv = dt * w.da;
      dv.middleCols(nv, nv).diagonal().array() += 1.0;
      pin::dIntegrate(m, q, step, Jq, pin::ARG0);
      pin::dIntegrate(m, q, step, Jv, pin::ARG1);
      Mat dq = dt * (Jv * dv);
      dq.leftCols(nv) += Jq;
      n.Fx.resize(2 * nv, 2 * nv), n.Fu.resize(2 * nv, nu);
      n.Fx << dq.leftCols(2 * nv), dv.leftCols(2 * nv);
      n.Fu << dq.rightCols(nu), dv.rightCols(nu);
    }

    // friction, on forces the dynamics just solved for: a relaxed barrier, and
    // an augmented Lagrangian that makes the cone hard as its multipliers
    // settle
    if (weights.friction.eps > 0 || weights.cone_rho > 0) {
      Mat Jl(3, nv), Jw;
      for (size_t i = 0; i < s.active.size(); ++i) {
        // a released contact carries no force, which its cone allows
        const int row = w.slot[i];
        if (row < 0)
          continue;
        const Contact &c = p.contacts[s.active[i]];
        const double scale =
            1.0 / (c.force_scale > 0 ? c.force_scale : mass * kGravity);
        const Vec3 f = w.lambda.segment<3>(3 * row);
        const Mat3 R =
            c.joint2 ? Mat3(w.data.oMi[c.joint2].rotation() * c.rot2) : c.rot2;
        const Eigen::Matrix<double, 5, 3> cone =
            scale * pyramid(c.friction) * R.transpose();
        Eigen::Matrix<double, 5, 1> z = cone * f;
        z[0] -= weights.min_force;
        Eigen::Matrix<double, 5, Eigen::Dynamic> dz;
        if (diff) {
          dz = cone * w.dl.middleRows(3 * row, 3);
          if (c.joint2) {
            point_jacobian(p, w, c.joint2, c.point2, Jl, &Jw);
            dz.leftCols(nv) += cone * skew(f) * Jw;
          }
        }
        for (int r = 0; r < 5; ++r) {
          BarrierValue b{0, 0, 0};
          if (weights.friction.eps > 0)
            b = relaxed_barrier(z[r], weights.friction);
          if (weights.cone_rho > 0) {
            const double rho = weights.cone_rho;
            const double mu = cone_multiplier(s, r, i), t = mu - rho * z[r];
            b.b += (std::max(t, 0.0) * std::max(t, 0.0) - mu * mu) / (2 * rho);
            if (t > 0)
              b.db -= t, b.ddb += rho;
          }
          b.b *= c.barrier, b.db *= c.barrier, b.ddb *= c.barrier;
          n.cost += dt * b.b;
          if (!diff)
            continue;
          const auto gx = dz.row(r).head(2 * nv), gu = dz.row(r).tail(nu);
          n.lx += dt * b.db * gx.transpose();
          n.lu += dt * b.db * gu.transpose();
          n.lxx.noalias() += dt * b.ddb * gx.transpose() * gx;
          n.lux.noalias() += dt * b.ddb * gu.transpose() * gx;
          n.luu.noalias() += dt * b.ddb * gu.transpose() * gu;
        }
      }
    }

    for (int i = 0; i < nu; ++i) {
      const double lim = m.effortLimit[6 + i], e = (u[i] - s.u_ref[i]) / lim;
      n.cost += 0.5 * dt * weights.u[i] * e * e;
      if (diff)
        n.lu[i] += dt * weights.u[i] * e / lim,
            n.luu(i, i) += dt * weights.u[i] / (lim * lim);
      if (weights.torque.eps <= 0)
        continue;
      for (double sign : {1.0, -1.0}) {
        const auto b = relaxed_barrier(1.0 - sign * u[i] / lim, weights.torque);
        n.cost += dt * b.b;
        if (diff)
          n.lu[i] -= dt * sign * b.db / lim,
              n.luu(i, i) += dt * b.ddb / (lim * lim);
      }
    }

    // contacts that close as the next stage starts stop dead, with everything
    // already closed still held
    if (!next->closing.empty() && weights.touch > 0) {
      auto &d = w.data;
      pin::computeForwardKinematicsDerivatives(m, d, qnext, vnext,
                                               Vec::Zero(nv));
      Mat vq(3, nv), vv(3, nv), J(3, 2 * nv);
      for (int id : next->closing) {
        const Contact &c = p.contacts[id];
        Vec3 r = Vec3::Zero();
        J.setZero();
        auto add = [&](pin::JointIndex j, const Vec3 &point, double sign) {
          vq.setZero(), vv.setZero();
          pin::getPointVelocityDerivatives(m, d, j,
                                           pin::SE3(Mat3::Identity(), point),
                                           pin::LOCAL_WORLD_ALIGNED, vq, vv);
          r += sign * (vv * vnext);
          J.leftCols(nv) += sign * vq, J.rightCols(nv) += sign * vv;
        };
        add(c.joint1, c.point1, 1.0);
        if (c.joint2)
          add(c.joint2, c.point2, -1.0);
        n.cost += 0.5 * weights.touch * r.squaredNorm();
        if (!diff)
          continue;
        const Mat rx = J * n.Fx, ru = J * n.Fu;
        n.lx.noalias() += weights.touch * rx.transpose() * r;
        n.lu.noalias() += weights.touch * ru.transpose() * r;
        n.lxx.noalias() += weights.touch * rx.transpose() * rx;
        n.lux.noalias() += weights.touch * ru.transpose() * rx;
        n.luu.noalias() += weights.touch * ru.transpose() * ru;
      }
    }
    if (!next->closing.empty()) {
      Vec vplus;
      Mat Iq, Iv;
      impact(p, w, qnext, vnext, next->active, vplus, diff ? &Iq : nullptr,
             diff ? &Iv : nullptr);
      if (diff) {
        n.Fx.bottomRows(nv) =
            (Iq * n.Fx.topRows(nv) + Iv * n.Fx.bottomRows(nv)).eval();
        n.Fu.bottomRows(nv) =
            (Iq * n.Fu.topRows(nv) + Iv * n.Fu.bottomRows(nv)).eval();
      }
      vnext = vplus;
    }
    n.xnext.resize(nq + nv);
    n.xnext << qnext, vnext;
  }

  // state costs; the terminal stage keeps its dt as the cost's time scale
  Vec e(nv);
  pin::difference(m, s.q_ref, q, e);
  const double wq = dt * s.weight;
  const Vec wqv = s.q_weight.size() == nv
                      ? Vec(weights.q.cwiseProduct(s.q_weight))
                      : weights.q;
  n.cost += 0.5 * wq * e.dot(wqv.cwiseProduct(e));
  const Vec ev = v - s.v_ref;
  n.cost += 0.5 * wq * ev.dot(weights.v.cwiseProduct(ev));
  if (diff) {
    Mat Jd = Mat::Zero(nv, nv);
    pin::dDifference(m, s.q_ref, q, Jd, pin::ARG1);
    const Mat WJ = wq * wqv.asDiagonal() * Jd;
    n.lx.head(nv) += WJ.transpose() * e;
    n.lxx.topLeftCorner(nv, nv).noalias() += Jd.transpose() * WJ;
    n.lx.tail(nv) += wq * weights.v.cwiseProduct(ev);
    n.lxx.bottomRightCorner(nv, nv).diagonal() += wq * weights.v;
  }
  for (int i = 0; i < nj; ++i) {
    const int iq = 7 + i, iv = 6 + i;
    if (weights.joint.eps > 0) {
      for (double sign : {1.0, -1.0}) {
        const double z = sign > 0 ? m.upperPositionLimit[iq] - q[iq]
                                  : q[iq] - m.lowerPositionLimit[iq];
        const auto b = relaxed_barrier(z, weights.joint);
        n.cost += dt * b.b;
        if (diff)
          n.lx[iv] -= dt * sign * b.db, n.lxx(iv, iv) += dt * b.ddb;
      }
    }
    if (weights.joint_vel.eps > 0) {
      const double lim = m.velocityLimit[iv];
      for (double sign : {1.0, -1.0}) {
        const auto b =
            relaxed_barrier(1.0 - sign * v[iv] / lim, weights.joint_vel);
        n.cost += dt * b.b;
        if (diff)
          n.lx[nv + iv] -= dt * sign * b.db / lim,
              n.lxx(nv + iv, nv + iv) += dt * b.ddb / (lim * lim);
      }
    }
  }

  if (diff) {
    pin::computeJointJacobians(m, w.data, q);
  } else {
    pin::forwardKinematics(m, w.data, q);
  }
  Mat Jl(3, nv), Jw;
  for (size_t i = 0; i < p.points.size(); ++i) {
    const double wp = wq * s.point_weight[i];
    if (wp <= 0)
      continue;
    const Vec3 ep = w.data.oMi[p.points[i].joint].act(p.points[i].point) -
                    s.point_ref.col(i);
    const Vec3 g = wp * weights.point.cwiseProduct(ep);
    n.cost += 0.5 * g.dot(ep);
    if (!diff)
      continue;
    point_jacobian(p, w, p.points[i].joint, p.points[i].point, Jl, nullptr);
    n.lx.head(nv) += Jl.transpose() * g;
    n.lxx.topLeftCorner(nv, nv).noalias() +=
        Jl.transpose() * (wp * weights.point).asDiagonal() * Jl;
  }

  // signed height of a contact point over the surface it can touch
  auto height = [&](int id, bool with_grad, Eigen::RowVectorXd &g) {
    const Contact &c = p.contacts[id];
    const Vec3 p1 = w.data.oMi[c.joint1].act(c.point1);
    const Vec3 p2 =
        c.joint2 ? Vec3(w.data.oMi[c.joint2].act(c.point2)) : c.point2;
    const Vec3 nrm = c.joint2
                         ? Vec3(w.data.oMi[c.joint2].rotation() * c.rot2.col(2))
                         : Vec3(c.rot2.col(2));
    if (with_grad) {
      point_jacobian(p, w, c.joint1, c.point1, Jl, nullptr);
      g = nrm.transpose() * Jl;
      if (c.joint2) {
        point_jacobian(p, w, c.joint2, c.point2, Jl, &Jw);
        g -= nrm.transpose() * Jl;
        g -= (p1 - p2).transpose() * skew(nrm) * Jw;
      }
    }
    return nrm.dot(p1 - p2);
  };
  Eigen::RowVectorXd g;
  for (int id : s.closing) {
    const double h = height(id, diff, g);
    n.cost += 0.5 * weights.landing * h * h;
    if (const Contact &k = p.contacts[id]; k.joint2)
      n.cost += 0.5 * weights.grasp *
                (w.data.oMi[k.joint1].act(k.point1) -
                 w.data.oMi[k.joint2].act(k.point2))
                    .squaredNorm();
    if (!diff)
      continue;
    n.lx.head(nv) += weights.landing * h * g.transpose();
    n.lxx.topLeftCorner(nv, nv).noalias() +=
        weights.landing * g.transpose() * g;
    const Contact &c = p.contacts[id];
    if (!c.joint2 || weights.grasp <= 0)
      continue;
    const Vec3 e =
        w.data.oMi[c.joint1].act(c.point1) - w.data.oMi[c.joint2].act(c.point2);
    Mat J1(3, nv);
    point_jacobian(p, w, c.joint1, c.point1, J1, nullptr);
    point_jacobian(p, w, c.joint2, c.point2, Jl, nullptr);
    J1 -= Jl;
    n.lx.head(nv) += weights.grasp * J1.transpose() * e;
    n.lxx.topLeftCorner(nv, nv).noalias() +=
        weights.grasp * J1.transpose() * J1;
  }
  if (weights.clearance.eps > 0 || weights.palm_clearance.eps > 0) {
    for (int id : s.open) {
      const Barrier &soft =
          p.contacts[id].joint2 ? weights.palm_clearance : weights.clearance;
      if (soft.eps <= 0)
        continue;
      const auto b = relaxed_barrier(height(id, diff, g), soft);
      n.cost += dt * b.b;
      if (!diff)
        continue;
      n.lx.head(nv) += dt * b.db * g.transpose();
      n.lxx.topLeftCorner(nv, nv).noalias() += dt * b.ddb * g.transpose() * g;
    }
  }
  if (weights.self_contact > 0) {
    const double ws = dt * weights.self_contact;
    std::vector<Vec3> at(p.spheres.size());
    for (size_t i = 0; i < at.size(); ++i)
      at[i] = w.data.oMi[p.spheres[i].joint].act(p.spheres[i].point);
    Mat Jb(3, nv);
    for (const auto &pair : p.sphere_pairs) {
      const Sphere &a = p.spheres[pair[0]], &b = p.spheres[pair[1]];
      const Vec3 d = at[pair[0]] - at[pair[1]];
      const double len = d.norm(),
                   gap = len - a.radius - b.radius - weights.self_margin;
      if (gap >= 0 || len < 1e-9)
        continue;
      n.cost += 0.5 * ws * gap * gap;
      if (!diff)
        continue;
      point_jacobian(p, w, a.joint, a.point, Jl, nullptr);
      point_jacobian(p, w, b.joint, b.point, Jb, nullptr);
      const Eigen::RowVectorXd gs = (d / len).transpose() * (Jl - Jb);
      n.lx.head(nv) += ws * gap * gs.transpose();
      n.lxx.topLeftCorner(nv, nv).noalias() += ws * gs.transpose() * gs;
    }
  }
}

void Solver::eval_centroidal(const Stage &s, bool last, const Vec &x,
                             const Vec &u, Node &n, bool diff) const {
  const int nc = last ? 0 : static_cast<int>(s.active.size()), nu = 3 * nc;
  const double dt = s.dt, wt = dt * s.weight;
  Vec unit = Vec::Ones(9);
  unit.tail(6) /= mass; // momenta are weighted per unit mass
  const Vec w9 = wt * weights.centroidal.cwiseProduct(unit).cwiseProduct(unit);
  const Vec e = x - s.c_ref;
  n.cost += 0.5 * e.dot(w9.cwiseProduct(e));
  if (diff) {
    n.lx = w9.cwiseProduct(e);
    n.lxx = w9.asDiagonal();
    n.lu.setZero(nu), n.luu.setZero(nu, nu), n.lux.setZero(nu, 9);
  }
  if (last)
    return;

  const Vec3 c = x.head<3>(), l = x.segment<3>(3), k = x.tail<3>();
  Vec3 force(0, 0, -mass * kGravity), moment = Vec3::Zero();
  for (int i = 0; i < nc; ++i) {
    const Vec3 f = u.segment<3>(3 * i);
    force += f;
    moment += Vec3(s.contact_pos.col(i) - c).cross(f);
  }
  const Vec3 lnext = l + dt * force;
  n.xnext.resize(9);
  n.xnext << c + dt / mass * lnext, lnext, k + dt * moment;
  if (diff) {
    n.Fx.setIdentity(9, 9);
    n.Fx.block<3, 3>(0, 3) = dt / mass * Mat3::Identity();
    n.Fu.setZero(9, nu);
    for (int i = 0; i < nc; ++i) {
      n.Fx.block<3, 3>(6, 0) += dt * skew(u.segment<3>(3 * i));
      n.Fu.block<3, 3>(0, 3 * i) = dt * dt / mass * Mat3::Identity();
      n.Fu.block<3, 3>(3, 3 * i) = dt * Mat3::Identity();
      n.Fu.block<3, 3>(6, 3 * i) = dt * skew(Vec3(s.contact_pos.col(i)) - c);
    }
  }

  const double scale = 1.0 / (mass * kGravity),
               wf = dt * weights.centroidal_force * scale * scale;
  for (int i = 0; i < nc; ++i) {
    const Contact &ct = plant->contacts[s.active[i]];
    const Vec3 f = u.segment<3>(3 * i),
               ef = f - Vec3(0, 0, mass * kGravity / nc);
    n.cost += 0.5 * wf * ef.squaredNorm();
    if (diff)
      n.lu.segment<3>(3 * i) += wf * ef,
          n.luu.block<3, 3>(3 * i, 3 * i) += wf * Mat3::Identity();
    if (weights.centroidal_friction.eps <= 0)
      continue;
    const Eigen::Matrix<double, 5, 3> cone = scale * pyramid(ct.friction);
    const Eigen::Matrix<double, 5, 1> z = cone * f;
    for (int r = 0; r < 5; ++r) {
      const auto b = relaxed_barrier(z[r], weights.centroidal_friction);
      n.cost += dt * b.b;
      if (!diff)
        continue;
      n.lu.segment<3>(3 * i) += dt * b.db * cone.row(r).transpose();
      n.luu.block<3, 3>(3 * i, 3 * i) +=
          dt * b.ddb * cone.row(r).transpose() * cone.row(r);
    }
  }
}

Mat Solver::cone(const Stage &s, const Vec &x, const Vec &u) {
  const Plant &p = *plant;
  Workspace &w = *work_[0];
  forward(p, w, x.head(p.nq()), x.tail(p.nv()), u, s.active);
  Mat z = Mat::Zero(5, s.active.size());
  for (size_t i = 0; i < s.active.size(); ++i) {
    const int row = w.slot[i];
    if (row < 0)
      continue;
    const Contact &c = p.contacts[s.active[i]];
    const double scale =
        1.0 / (c.force_scale > 0 ? c.force_scale : mass * kGravity);
    const Mat3 R =
        c.joint2 ? Mat3(w.data.oMi[c.joint2].rotation() * c.rot2) : c.rot2;
    z.col(i) = scale * pyramid(c.friction) * R.transpose() *
               w.lambda.segment<3>(3 * row);
    z(0, i) -= weights.min_force;
  }
  return z;
}

void Solver::eval(Workspace &w, const Stage &s, const Stage *next, const Vec &x,
                  const Vec &u, Node &n, bool diff) const {
  n.cost = 0;
  switch (s.kind) {
  case StageKind::kWholeBody:
    eval_whole_body(w, s, next, x, u, n, diff);
    break;
  case StageKind::kCentroidal:
    eval_centroidal(s, next == nullptr, x, u, n, diff);
    break;
  case StageKind::kProjection:
    centroidal(*plant, w, x.head(plant->nq()), x.tail(plant->nv()), n.xnext,
               diff ? &n.Fx : nullptr);
    if (diff) {
      const int nd = plant->ndx();
      n.Fu.resize(9, 0), n.lu.resize(0), n.luu.resize(0, 0),
          n.lux.resize(0, nd);
      n.lx.setZero(nd), n.lxx.setZero(nd, nd);
    }
    break;
  }
}

Result Solver::solve(const std::vector<Stage> &stages, const Vec &x0,
                     std::vector<Vec> xs, std::vector<Vec> us) {
  const int N = static_cast<int>(stages.size()); // the last stage is terminal
  if (N < 2 || static_cast<int>(xs.size()) != N ||
      static_cast<int>(us.size()) != N - 1)
    throw std::invalid_argument(
        "need one state per stage and one control per stage but the last");
  for (int k = 0; k < N; ++k) {
    if (xs[k].size() != nx(stages[k]))
      throw std::invalid_argument("state size at stage " + std::to_string(k));
    if (k < N - 1 && us[k].size() != nu(stages[k]))
      throw std::invalid_argument("control size at stage " + std::to_string(k));
  }
  const int threads = static_cast<int>(work_.size());
  static const Vec none;

  // cost and summed dynamics gap (1-norm) of a trajectory; every stage is
  // independent
  auto sweep = [&](const std::vector<Vec> &X, const std::vector<Vec> &U,
                   std::vector<Node> &nodes, bool diff, double &cost,
                   double &gap) {
#pragma omp parallel for num_threads(threads) schedule(dynamic)
    for (int k = 0; k < N; ++k) {
      const bool last = k == N - 1;
      eval(*work_[omp_get_thread_num()], stages[k],
           last ? nullptr : &stages[k + 1], X[k], last ? none : U[k], nodes[k],
           diff);
      if (!last)
        nodes[k].gap = difference(stages[k + 1], X[k + 1], nodes[k].xnext);
    }
    cost = gap = 0;
    for (int k = 0; k < N; ++k) {
      cost += nodes[k].cost;
      if (k == N - 1)
        continue;
      // momenta count per unit mass, like the whole-body velocities they follow
      const bool tail = stages[k + 1].kind == StageKind::kCentroidal;
      gap += tail ? nodes[k].gap.head<3>().lpNorm<1>() +
                        nodes[k].gap.tail<6>().lpNorm<1>() / mass
                  : nodes[k].gap.lpNorm<1>();
    }
    return std::isfinite(cost) && std::isfinite(gap);
  };

  Result r;
  std::vector<Node> nodes(N), trial(N);
  std::vector<Vec> kff(N - 1), dx(N), du(N - 1), Xt(N), Ut(N - 1);
  r.K.resize(N - 1);
  double reg = options.reg;
  xs[0] = x0;

  for (int it = 0; it < options.max_iters; ++it) {
    if (!sweep(xs, us, nodes, true, r.cost, r.gap))
      throw std::runtime_error("non-finite trajectory");
    if (it == 0)
      r.costs.push_back(r.cost), r.gaps.push_back(r.gap);

    bool ok = false;
    while (!ok && reg < 1e6) {
      ok = true;
      Vec Vx = nodes[N - 1].lx;
      Mat Vxx = nodes[N - 1].lxx;
      for (int k = N - 2; k >= 0; --k) {
        const Node &n = nodes[k];
        const Vec Vg = Vx + Vxx * n.gap;
        const Mat VF = Vxx * n.Fx;
        Vec Qx = n.lx + n.Fx.transpose() * Vg;
        Mat Qxx = n.lxx;
        Qxx.noalias() += n.Fx.transpose() * VF;
        if (n.Fu.cols() > 0) {
          const Vec Qu = n.lu + n.Fu.transpose() * Vg;
          Mat Qux = n.lux, Quu = n.luu;
          Qux.noalias() += n.Fu.transpose() * VF;
          Quu.noalias() += n.Fu.transpose() * (Vxx * n.Fu);
          Quu.diagonal().array() += reg;
          const Eigen::LLT<Mat> llt(Quu);
          if (llt.info() != Eigen::Success) {
            ok = false;
            break;
          }
          kff[k] = -llt.solve(Qu);
          r.K[k] = -llt.solve(Qux);
          Qx.noalias() += Qux.transpose() * kff[k];
          Qxx.noalias() += Qux.transpose() * r.K[k];
        } else {
          kff[k].resize(0);
          r.K[k].resize(0, n.Fx.cols());
        }
        Vx = Qx;
        Vxx = 0.5 * (Qxx + Qxx.transpose());
      }
      if (!ok)
        reg = std::max(10 * reg, 1e-6);
    }
    if (!ok)
      break;

    // step of the linearized system, which closes every gap
    double lin = 0, quad = 0;
    dx[0] = Vec::Zero(ndx(stages[0]));
    for (int k = 0; k < N; ++k) {
      const Node &n = nodes[k];
      lin += n.lx.dot(dx[k]);
      quad += dx[k].dot(n.lxx * dx[k]);
      if (k == N - 1)
        break;
      du[k] = kff[k] + r.K[k] * dx[k];
      lin += n.lu.dot(du[k]);
      quad += du[k].dot(n.luu * du[k]) + 2 * du[k].dot(n.lux * dx[k]);
      dx[k + 1] = n.Fx * dx[k] + n.Fu * du[k] + n.gap;
    }
    r.expected = lin + 0.5 * quad;
    if (std::abs(r.expected) < options.cost_tol * (1 + std::abs(r.cost)) &&
        r.gap < options.feas_tol) {
      r.converged = true;
      break;
    }

    // the least gap weight that makes the step a descent direction of the merit
    const double rho =
        r.gap > 1e-9
            ? std::max(1e-3, 2 * (lin + 0.5 * std::max(0.0, quad)) / r.gap)
            : 0.0;
    const double merit = r.cost + rho * r.gap, slope = lin - rho * r.gap;
    double alpha = 1.0;
    bool accepted = false;
    for (; alpha > 1e-3; alpha *= 0.5) {
      for (int k = 0; k < N; ++k) {
        Xt[k] = integrate(stages[k], xs[k], alpha * dx[k]);
        if (k < N - 1)
          Ut[k] = us[k] + alpha * du[k];
      }
      double cost, gap;
      if (sweep(Xt, Ut, trial, false, cost, gap) &&
          cost + rho * gap <= merit + 1e-2 * alpha * slope) {
        std::swap(xs, Xt), std::swap(us, Ut);
        r.cost = cost, r.gap = gap;
        accepted = true;
        break;
      }
    }
    ++r.iters;
    r.costs.push_back(r.cost), r.gaps.push_back(r.gap),
        r.steps.push_back(accepted ? alpha : 0.0);
    if (options.verbose)
      std::printf("%3d cost %.5g gap %.3g step %.3g expected %.3g reg %.1g\n",
                  it, r.cost, r.gap, r.steps.back(), r.expected, reg);
    if (accepted) {
      reg = std::max(options.reg, reg / 10);
    } else {
      reg = std::max(10 * reg, 1e-6);
      if (reg >= 1e6)
        break;
    }
  }
  r.xs = std::move(xs);
  r.us = std::move(us);
  return r;
}

} // namespace cafe
