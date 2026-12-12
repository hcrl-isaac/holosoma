#include "plant.hpp"
#include <algorithm>

#include <stdexcept>

#include <pinocchio/algorithm/center-of-mass.hpp>
#include <pinocchio/algorithm/centroidal-derivatives.hpp>
#include <pinocchio/algorithm/centroidal.hpp>
#include <pinocchio/algorithm/crba.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/kinematics-derivatives.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/rnea-derivatives.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/parsers/urdf.hpp>

namespace pin = pinocchio;

namespace cafe {

Mat3 skew(const Vec3 &v) {
  Mat3 s;
  s << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
  return s;
}

Plant::Plant(const std::string &urdf, double object_mass,
             const Vec3 &object_inertia) {
  pin::urdf::buildModel(urdf, pin::JointModelFreeFlyer(), model);
  nu_ = model.nv - 6;
  if (object_mass > 0) {
    const auto id = model.addJoint(0, pin::JointModelFreeFlyer(),
                                   pin::SE3::Identity(), "object");
    model.appendBodyToJoint(id,
                            pin::Inertia(object_mass, Vec3::Zero(),
                                         Mat3(object_inertia.asDiagonal())),
                            pin::SE3::Identity());
    model.addJointFrame(id);
  }
}

int Plant::add_contact(const std::string &frame1, const std::string &body2,
                       const Vec3 &point2, const Mat3 &rot2, double friction,
                       double force_scale, double barrier) {
  if (!model.existFrame(frame1))
    throw std::invalid_argument("no frame " + frame1);
  const auto &f = model.frames[model.getFrameId(frame1)];
  Contact c;
  c.name = frame1 + ":" + body2;
  c.joint1 = f.parentJoint;
  c.point1 = f.placement.translation();
  if (body2 != "world") {
    if (!model.existJointName(body2))
      throw std::invalid_argument("no joint " + body2);
    c.joint2 = model.getJointId(body2);
  }
  c.point2 = point2;
  c.rot2 = rot2;
  c.friction = friction;
  c.force_scale = force_scale;
  c.barrier = barrier;
  contacts.push_back(c);
  return static_cast<int>(contacts.size()) - 1;
}

void Plant::add_frame(const std::string &name, const std::string &parent,
                      const Vec3 &offset) {
  if (!model.existFrame(parent))
    throw std::invalid_argument("no frame " + parent);
  const auto id = model.getFrameId(parent);
  const auto f = model.frames[id];
  model.addFrame(pin::Frame(name, f.parentJoint, id,
                            f.placement * pin::SE3(Mat3::Identity(), offset),
                            pin::OP_FRAME));
}

int Plant::add_point(const std::string &frame) {
  if (!model.existFrame(frame))
    throw std::invalid_argument("no frame " + frame);
  const auto &f = model.frames[model.getFrameId(frame)];
  points.push_back({frame, f.parentJoint, f.placement.translation()});
  return static_cast<int>(points.size()) - 1;
}

int Plant::add_sphere(const std::string &frame, const Vec3 &offset,
                      double radius) {
  if (!model.existFrame(frame))
    throw std::invalid_argument("no frame " + frame);
  const auto &f = model.frames[model.getFrameId(frame)];
  spheres.push_back({frame, f.parentJoint, f.placement.act(offset), radius});
  return static_cast<int>(spheres.size()) - 1;
}

void Plant::add_sphere_pair(int a, int b) {
  const int n = static_cast<int>(spheres.size());
  if (a < 0 || b < 0 || a >= n || b >= n || a == b)
    throw std::invalid_argument("bad sphere pair");
  sphere_pairs.push_back({a, b});
}

Workspace::Workspace(const Plant &plant)
    : data(plant.model), fext(plant.model.njoints, pin::Force::Zero()) {
  const int nv = plant.nv();
  dtau_dq.setZero(nv, nv);
  dtau_dv.setZero(nv, nv);
  dtau_da.setZero(nv, nv);
}

void point_jacobian(const Plant &plant, const Workspace &w,
                    pin::JointIndex joint, const Vec3 &point,
                    Eigen::Ref<Mat> linear, Mat *angular) {
  const auto &m = plant.model;
  linear.setZero();
  if (angular)
    angular->setZero(3, m.nv);
  if (joint == 0)
    return;
  const Vec3 pw = w.data.oMi[joint].act(point);
  for (int c = m.joints[joint].idx_v() + m.joints[joint].nv() - 1; c >= 0;
       c = w.data.parents_fromRow[c]) {
    const Vec3 lin = w.data.J.col(c).head<3>(), ang = w.data.J.col(c).tail<3>();
    linear.col(c) = lin + ang.cross(pw);
    if (angular)
      angular->col(c) = ang;
  }
}

namespace {

struct PointKin {
  Vec3 pos, vel, acc; // classical acceleration, at the joint acceleration the
                      // kinematics were run with
};

PointKin point_kin(const pin::Data &d, pin::JointIndex j, const Vec3 &p) {
  if (j == 0)
    return {p, Vec3::Zero(), Vec3::Zero()};
  const Mat3 R = d.oMi[j].rotation();
  const Vec3 w = d.v[j].angular();
  const Vec3 vl = d.v[j].linear() + w.cross(p);
  return {d.oMi[j].act(p), R * vl,
          R * (d.a[j].linear() + d.a[j].angular().cross(p) + w.cross(vl))};
}

void stack_jacobian(const Plant &plant, Workspace &w) {
  const int nc = static_cast<int>(w.active.size());
  w.J.setZero(3 * nc, plant.nv());
  Mat J2(3, plant.nv());
  for (int i = 0; i < nc; ++i) {
    const Contact &c = plant.contacts[w.active[i]];
    point_jacobian(plant, w, c.joint1, c.point1, w.J.middleRows(3 * i, 3),
                   nullptr);
    if (c.joint2) {
      point_jacobian(plant, w, c.joint2, c.point2, J2, nullptr);
      w.J.middleRows(3 * i, 3) -= J2;
    }
  }
}

void mass_matrix(const Plant &plant, Workspace &w, const Vec &q) {
  w.data.M.setZero();
  pin::crba(plant.model, w.data, q, pin::Convention::WORLD);
  w.M = w.data.M.selfadjointView<Eigen::Upper>();
  w.lltM.compute(w.M);
}

void group_contacts(const Plant &plant, Workspace &w) {
  w.groups.clear();
  std::vector<bool> used(w.active.size(), false);
  for (size_t i = 0; i < w.active.size(); ++i) {
    if (used[i])
      continue;
    const Contact &a = plant.contacts[w.active[i]];
    ContactGroup g;
    g.joint = a.joint1;
    for (size_t j = i; j < w.active.size(); ++j) {
      const Contact &b = plant.contacts[w.active[j]];
      if (b.joint1 == a.joint1 && b.joint2 == a.joint2)
        g.rows.push_back(static_cast<int>(j)), used[j] = true;
    }
    const int n = static_cast<int>(g.rows.size());
    if (n < 2)
      continue;
    // point accelerations a rigid body can have; everything orthogonal to them
    // is internal
    Mat rigid(3 * n, 6);
    for (int k = 0; k < n; ++k) {
      const Vec3 r = plant.contacts[w.active[g.rows[k]]].point1 - a.point1;
      rigid.middleRows(3 * k, 3) << Mat3::Identity(), -skew(r) / 0.1;
    }
    const Eigen::ColPivHouseholderQR<Mat> qr(rigid);
    const Mat basis = Mat(qr.householderQ()).leftCols(qr.rank());
    g.internal = Mat::Identity(3 * n, 3 * n) - basis * basis.transpose();
    w.groups.push_back(std::move(g));
  }
}

void factor_contacts(const Plant &plant, Workspace &w) {
  w.MinvJt = w.lltM.solve(w.J.transpose());
  w.A.noalias() = w.J * w.MinvJt;
  w.A.diagonal().array() += plant.params.compliance;
  group_contacts(plant, w);
  for (const auto &g : w.groups) {
    const Mat3 R = w.data.oMi[g.joint].rotation();
    for (size_t i = 0; i < g.rows.size(); ++i)
      for (size_t j = 0; j < g.rows.size(); ++j)
        w.A.block<3, 3>(3 * g.rows[i], 3 * g.rows[j]) +=
            plant.params.internal * R * g.internal.block<3, 3>(3 * i, 3 * j) *
            R.transpose();
  }
  w.lltA.compute(w.A);
}

// d(compliance * lambda)/dq from the internal patterns turning with their body.
void add_internal_term(const Plant &plant, const Workspace &w,
                       const Vec &lambda, Mat &r2) {
  Mat Jl(3, plant.nv()), Jw(3, plant.nv());
  for (const auto &g : w.groups) {
    const Mat3 R = w.data.oMi[g.joint].rotation();
    point_jacobian(plant, w, g.joint, Vec3::Zero(), Jl, &Jw);
    for (size_t i = 0; i < g.rows.size(); ++i) {
      Vec3 y = Vec3::Zero();
      Mat3 d = Mat3::Zero();
      for (size_t j = 0; j < g.rows.size(); ++j) {
        const Mat3 C = plant.params.internal * R *
                       g.internal.block<3, 3>(3 * i, 3 * j) * R.transpose();
        const Vec3 f = lambda.segment<3>(3 * g.rows[j]);
        y += C * f;
        d += C * skew(f);
      }
      r2.block(3 * g.rows[i], 0, 3, plant.nv()) += (d - skew(y)) * Jw;
    }
  }
}

Vec3 world_normal(const Contact &c, const pin::Data &d) {
  return c.joint2 ? Vec3(d.oMi[c.joint2].rotation() * c.rot2.col(2))
                  : Vec3(c.rot2.col(2));
}

void set_fext(const Plant &plant, Workspace &w, const Vec &lambda) {
  for (auto &f : w.fext)
    f.setZero();
  for (size_t i = 0; i < w.active.size(); ++i) {
    const Contact &c = plant.contacts[w.active[i]];
    const Vec3 f = lambda.segment<3>(3 * i);
    const Vec3 f1 = w.data.oMi[c.joint1].rotation().transpose() * f;
    w.fext[c.joint1] += pin::Force(f1, c.point1.cross(f1));
    if (c.joint2) {
      const Vec3 f2 = -(w.data.oMi[c.joint2].rotation().transpose() * f);
      w.fext[c.joint2] += pin::Force(f2, c.point2.cross(f2));
    }
  }
}

// The part of d(-J'f)/dq that comes from forces staying fixed in the world, not
// in the links they act on.
void add_world_force_term(const Plant &plant, const Workspace &w,
                          const Vec &lambda, Mat &dq) {
  Mat Jl(3, plant.nv()), Jw(3, plant.nv());
  for (size_t i = 0; i < w.active.size(); ++i) {
    const Contact &c = plant.contacts[w.active[i]];
    const Mat3 fx = skew(lambda.segment<3>(3 * i));
    point_jacobian(plant, w, c.joint1, c.point1, Jl, &Jw);
    dq.noalias() -= Jl.transpose() * (fx * Jw);
    if (c.joint2) {
      point_jacobian(plant, w, c.joint2, c.point2, Jl, &Jw);
      dq.noalias() += Jl.transpose() * (fx * Jw);
    }
  }
}

void rnea_derivatives(const Plant &plant, Workspace &w, const Vec &q,
                      const Vec &v, const Vec &a) {
  w.dtau_dq.setZero();
  w.dtau_dv.setZero();
  w.dtau_da.setZero();
  pin::computeRNEADerivatives(plant.model, w.data, q, v, a, w.fext, w.dtau_dq,
                              w.dtau_dv, w.dtau_da);
}

} // namespace

void forward(const Plant &plant, Workspace &w, const Vec &q, const Vec &v,
             const Vec &u, const std::vector<int> &active) {
  const auto &m = plant.model;
  auto &d = w.data;
  w.active = active;
  w.slot.resize(active.size());
  for (size_t i = 0; i < active.size(); ++i)
    w.slot[i] = static_cast<int>(i);

  mass_matrix(plant, w, q);
  Vec tau = -pin::nonLinearEffects(m, d, q, v);
  tau.segment(6, plant.nu()) += u;
  tau -= m.damping.cwiseProduct(v);
  const Vec free = w.lltM.solve(tau);
  if (!active.empty()) {
    pin::forwardKinematics(m, d, q, v, Vec::Zero(m.nv));
    pin::computeJointJacobians(m, d);
  }
  // a released contact is one that would have to pull; the rest are solved
  // again without it, until every closed contact pushes
  for (size_t pass = 0; pass <= active.size(); ++pass) {
    const int nc = static_cast<int>(w.active.size());
    w.a = free;
    w.lambda.setZero(3 * nc);
    w.J.setZero(3 * nc, m.nv);
    if (nc == 0)
      break;
    stack_jacobian(plant, w);
    factor_contacts(plant, w);
    Vec rhs = w.J * w.a;
    for (int i = 0; i < nc; ++i) {
      const Contact &c = plant.contacts[w.active[i]];
      const PointKin k1 = point_kin(d, c.joint1, c.point1),
                     k2 = point_kin(d, c.joint2, c.point2);
      const Vec3 n = world_normal(c, d);
      rhs.segment<3>(3 * i) +=
          k1.acc - k2.acc + plant.params.damping * (k1.vel - k2.vel) +
          plant.params.stiffness * n.dot(k1.pos - k2.pos) * n;
    }
    w.lambda = -w.lltA.solve(rhs);
    w.a += w.MinvJt * w.lambda;
    if (!plant.params.unilateral)
      break;
    std::vector<int> keep;
    for (int i = 0; i < nc; ++i)
      if (world_normal(plant.contacts[w.active[i]], d)
              .dot(w.lambda.segment<3>(3 * i)) >= 0)
        keep.push_back(i);
    if (static_cast<int>(keep.size()) == nc)
      break;
    std::vector<int> next;
    for (int i : keep)
      next.push_back(w.active[i]);
    for (auto &s : w.slot)
      if (s >= 0) {
        const auto it = std::find(keep.begin(), keep.end(), s);
        s = it == keep.end() ? -1 : static_cast<int>(it - keep.begin());
      }
    w.active = std::move(next);
  }
}

void forward_diff(const Plant &plant, Workspace &w, const Vec &q,
                  const Vec &v) {
  const auto &m = plant.model;
  auto &d = w.data;
  const int nv = m.nv, nu = plant.nu(), nc = static_cast<int>(w.active.size());

  set_fext(plant, w, w.lambda);
  rnea_derivatives(plant, w, q, v, w.a);
  pin::computeForwardKinematicsDerivatives(m, d, q, v, w.a);
  add_world_force_term(plant, w, w.lambda, w.dtau_dq);

  Mat rhs = Mat::Zero(nv, 2 * nv + nu);
  rhs.leftCols(nv) = -w.dtau_dq;
  rhs.middleCols(nv, nv) = -w.dtau_dv;
  rhs.middleCols(nv, nv).diagonal() -= m.damping;
  rhs.block(6, 2 * nv, nu, nu).setIdentity();
  w.da = w.lltM.solve(rhs);
  w.dl.setZero(3 * nc, 2 * nv + nu);
  if (nc == 0)
    return;

  Mat r2 = w.J * w.da;
  using Mat3X = Eigen::Matrix<double, 3, Eigen::Dynamic>;
  Mat3X vq(3, nv), vv(3, nv), aq(3, nv), av(3, nv), aa(3, nv);
  Mat Jl(3, nv), Jw(3, nv);
  const double kd = plant.params.damping, kp = plant.params.stiffness;
  for (int i = 0; i < nc; ++i) {
    const Contact &c = plant.contacts[w.active[i]];
    const Vec3 n = world_normal(c, d);
    auto add = [&](pin::JointIndex j, const Vec3 &p, double s) {
      vq.setZero(), vv.setZero(), aq.setZero(), av.setZero(), aa.setZero();
      pin::getPointClassicAccelerationDerivatives(
          m, d, j, pin::SE3(Mat3::Identity(), p), pin::LOCAL_WORLD_ALIGNED, vq,
          vv, aq, av, aa);
      point_jacobian(plant, w, j, p, Jl, nullptr);
      r2.block(3 * i, 0, 3, nv) +=
          s * (aq + kd * vq + kp * n * (n.transpose() * Jl));
      r2.block(3 * i, nv, 3, nv) += s * (av + kd * vv);
    };
    add(c.joint1, c.point1, 1.0);
    if (c.joint2) {
      add(c.joint2, c.point2, -1.0);
      point_jacobian(plant, w, c.joint2, c.point2, Jl, &Jw);
      const Vec3 e =
          d.oMi[c.joint1].act(c.point1) - d.oMi[c.joint2].act(c.point2);
      const Mat dn = -skew(n) * Jw;
      r2.block(3 * i, 0, 3, nv) +=
          kp * (n.dot(e) * dn + n * (e.transpose() * dn));
    }
  }
  add_internal_term(plant, w, w.lambda, r2);
  w.dl = -w.lltA.solve(r2);
  w.da.noalias() += w.MinvJt * w.dl;
}

void impact(const Plant &plant, Workspace &w, const Vec &q, const Vec &v,
            const std::vector<int> &active, Vec &vplus, Mat *dq, Mat *dv) {
  const auto &m = plant.model;
  auto &d = w.data;
  w.active = active;
  const int nv = m.nv, nc = static_cast<int>(active.size());
  mass_matrix(plant, w, q);
  pin::computeJointJacobians(m, d, q);
  stack_jacobian(plant, w);
  factor_contacts(plant, w);
  const Vec impulse = -w.lltA.solve(w.J * v);
  const Vec jump = w.MinvJt * impulse;
  vplus = v + jump;
  if (!dq)
    return;

  // M(q) jump = J' impulse is inverse dynamics at zero velocity, less gravity
  const Vec zero = Vec::Zero(nv);
  set_fext(plant, w, impulse);
  rnea_derivatives(plant, w, q, zero, jump);
  Mat grav = Mat::Zero(nv, nv);
  pin::computeGeneralizedGravityDerivatives(m, d, q, grav);
  pin::computeForwardKinematicsDerivatives(m, d, q, vplus, zero);
  Mat dm = w.dtau_dq - grav;
  add_world_force_term(plant, w, impulse, dm);
  const Mat free = -w.lltM.solve(dm);
  Mat r2 = w.J * free;
  Eigen::Matrix<double, 3, Eigen::Dynamic> vq(3, nv), vv(3, nv);
  for (int i = 0; i < nc; ++i) {
    const Contact &c = plant.contacts[active[i]];
    auto add = [&](pin::JointIndex j, const Vec3 &p, double s) {
      vq.setZero(), vv.setZero();
      pin::getPointVelocityDerivatives(m, d, j, pin::SE3(Mat3::Identity(), p),
                                       pin::LOCAL_WORLD_ALIGNED, vq, vv);
      r2.middleRows(3 * i, 3) += s * vq;
    };
    add(c.joint1, c.point1, 1.0);
    if (c.joint2)
      add(c.joint2, c.point2, -1.0);
  }
  add_internal_term(plant, w, impulse, r2);
  *dq = free - w.MinvJt * w.lltA.solve(r2);
  *dv = Mat::Identity(nv, nv) - w.MinvJt * w.lltA.solve(w.J);
}

void centroidal(const Plant &plant, Workspace &w, const Vec &q, const Vec &v,
                Vec &out, Mat *dx) {
  const auto &m = plant.model;
  auto &d = w.data;
  const int nv = m.nv;
  if (dx) {
    Eigen::Matrix<double, 6, Eigen::Dynamic> h_q(6, nv), hd_q(6, nv),
        hd_v(6, nv), hd_a(6, nv);
    h_q.setZero(), hd_q.setZero(), hd_v.setZero(), hd_a.setZero();
    pin::computeCentroidalDynamicsDerivatives(m, d, q, v, Vec::Zero(nv), h_q,
                                              hd_q, hd_v, hd_a);
    dx->setZero(9, 2 * nv);
    dx->block(3, 0, 6, nv) = h_q;
    dx->block(3, nv, 6, nv) = hd_a; // the centroidal momentum matrix
    pin::jacobianCenterOfMass(m, d, q, false);
    dx->topLeftCorner(3, nv) = d.Jcom;
  }
  pin::computeCentroidalMomentum(m, d, q, v);
  out.resize(9);
  out << d.com[0], d.hg.linear(), d.hg.angular();
}

} // namespace cafe
