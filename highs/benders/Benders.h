#pragma once
#include <fstream>
#include <ios>
#include <set>
#include <regex>
#include <string>
#include <iostream>
#include "util/HighsInt.h"
#include "Highs.h"
#include "lp_data/HighsLp.h"
#include "io/SMPS.h"
#include "util/HighsSparseMatrix.h"
#include "ipm/hipo/ipm/Solver.h"

struct RowDivision {
  std::set<HighsInt> master_rows;
  std::set<HighsInt> subproblem_rows;
  std::set<HighsInt> mixed_rows;
  std::set<HighsInt> master_only_rows;
};

// struct BendersProblems {
//   Highs master;
//   Highs subproblem;
//   Highs feas_subproblem;
// };

struct MultiBendersProblems {
  Highs master;
  std::vector<Highs> subproblems;
  std::vector<Highs> feas_subproblems;
  MultiBendersProblems(unsigned long num_subproblems=1) :
     subproblems(num_subproblems), feas_subproblems(num_subproblems) {};
};

struct NonZeroVector {
  HighsInt number_of_nonzeros;
  std::vector<HighsInt> nonzero_indices;
  std::vector<double> nonzero_values;
  bool operator==(NonZeroVector const & other) const {
    return number_of_nonzeros == other.number_of_nonzeros &&
      nonzero_indices == other.nonzero_indices &&
      nonzero_values == other.nonzero_values;
  }
  NonZeroVector(HighsInt num_nz, std::vector<HighsInt> const & nz_ind, std::vector<double> const & nz_val)
  : number_of_nonzeros(num_nz), nonzero_indices(nz_ind), nonzero_values(nz_val) {}
  NonZeroVector(std::vector<double> const & vec) {
    for (std::vector<double>::size_type i = 0; i < vec.size(); ++i)
      if (vec.at(i) != 0) {
        nonzero_indices.push_back(i);
        nonzero_values.push_back(vec.at(i));
      }
    number_of_nonzeros = nonzero_indices.size();
  }
};

struct BendersIterationInfo {
  bool was_subproblem_feasible=true;
  bool was_error=false;
  double master_time=0;
  double sub_time=0;
};

enum CutType { Objective, Feasibility };

struct CutData {
  std::vector<double> master_multipliers;
  double dual_objective;
};

struct Cut {
  NonZeroVector coefficients;
  double rhs;
};

class CsvLogger : public std::ofstream {
  public:
  CsvLogger(std::string const & filename) : std::ofstream(filename, std::ios::app) {};
  virtual ~CsvLogger()=default;
  CsvLogger & operator<<(double val) { std::ofstream::operator<<(val) << ","; return *this;}
  CsvLogger & operator<<(int val) { std::ofstream::operator<<(val) << ","; return *this;}
  CsvLogger & operator<<(bool val) { std::ofstream::operator<<(val) << ","; return *this;}
  CsvLogger & operator<<(std::string const & val) { std::operator<<(*this, val) << ","; return *this; }
  CsvLogger & newline() { std::endl(*this); return *this; }
  CsvLogger & log_predicate(std::vector<bool> const & preds, std::string const & on_true, std::string const & on_false) {
    for (auto pred : preds) operator<<(pred ? on_true : on_false);
    return newline();
  }
  template <typename T>
  CsvLogger & log_with_note(T const & val, std::string const & note) {
    std::ofstream::operator<<(val) << note << ","; return *this;
  }
  template <typename T>
  CsvLogger & operator<<(std::vector<T> const & vals) {
    for (T const & val: vals) std::ofstream::operator<<(val) << ",";
    return newline();
  }
};

struct  BendersRet {
  double result;
  int iter;
  double gap;
  double master_time;
  double sub_time;
  bool was_error = false;
  BendersRet(double gap=0, double res=kHighsInf, BendersIterationInfo info={}, int iter=-1)
    : result(res), iter(iter), gap(gap), master_time(info.master_time), sub_time(info.sub_time) {}
  void note(double expected, std::string const & problem, std::string const & logfile) {
    CsvLogger of(logfile);
    of << problem << result << result - expected  << gap << iter << master_time << sub_time;
    of.newline();
  }
  std::string operator()() const { return std::to_string(result) + " " + std::to_string(iter);}
};


HighsInt find_row_index(std::vector<HighsInt> const & csr_starts, HighsInt index);
RowDivision divide_rows(std::vector<HighsInt> const & csr_index, std::vector<HighsInt> const & csr_starts, std::set<HighsInt> const & master_variables); 
RowDivision divide_rows(HighsSparseMatrix & constraint_matrix, std::set<HighsInt> const & master_variables);
void fix_variable(Highs & problem, HighsInt variable_index, double value);
// void unfreeze_mu(Highs & master, std::set<HighsInt> const & master_variables, HighsInt subproblem_no=0);
bool fix_master_variables(Highs & subproblem, std::set<HighsInt> const & master_variables, std::vector<double> const & master_values);
std::set<HighsInt> sequence_complement(std::set<HighsInt> const & set, HighsInt max_number);
void create_master_problem(Highs & master, HighsLp const & base_problem, std::set<HighsInt> const & master_variables, std::set<HighsInt> const & subproblem_rows, double subproblem_lb, int no_subproblems=1);
void create_subproblem(Highs & subproblem, HighsLp const & base_problem, std::set<HighsInt> const & master_variables, std::set<HighsInt> const & master_only_rows);
void create_feasibility_subproblem(Highs & feas_subproblem, HighsLp const & base_problem, std::set<HighsInt> const & master_variables, std::set<HighsInt> const & mixed_rows,  std::set<HighsInt> const & master_only_rows);
void create_feasibility_subproblem(Highs & feas_subproblem, HighsLp const & base_problem, std::set<HighsInt> const & master_variables, std::set<HighsInt> const & mixed_rows,  std::set<HighsInt> const & master_only_rows, 
  HighsSparseMatrix const & extension_matrix);
HighsSparseMatrix construct_extension_matrix(HighsLp const & base_problem, std::set<HighsInt> const & mixed_rows);
void decompose_problem(MultiBendersProblems & problems, HighsLp const & base_problem, std::set<HighsInt> const & master_variables, RowDivision const & row_division, double subproblem_lb);
void decompose_problem(MultiBendersProblems & problems, HighsLp & base_problem, std::set<HighsInt> const & master_variables, double subproblem_lb);
// std::vector<double> get_all_multipliers(Highs const & subproblem);
std::vector<double> get_master_multipliers(Highs const & subproblem, std::set<HighsInt> const & master_variables);
NonZeroVector create_nonzero_vector(std::vector<double> const & base_vector);
NonZeroVector add_mu_entry(NonZeroVector vector, HighsInt mu_index);
void add_nonzero_row(Highs & problem, double lower, double upper, NonZeroVector const & row_vector, std::string const & name="");
Cut form_cut(Highs const & subproblem, std::set<HighsInt> const & master_variables, std::vector<double> const & master_values, CutType cut_type, int subproblem_no=0);
std::set<HighsInt> discover_master_variables(std::vector<std::string> const & variable_names, std::regex const & master_name_pattern);
std::set<HighsInt> discover_master_variables(std::vector<std::string> const & variable_names, std::string const & master_name_pattern);
BendersIterationInfo solve_feasibility_subproblem(Highs & subproblem, BendersIterationInfo info, std::set<HighsInt> const & master_variables, std::vector<double> const & master_values);
BendersIterationInfo solve_subproblem(Highs & subproblem, BendersIterationInfo info, std::set<HighsInt> const & master_variables, std::vector<double> const & master_values);
// BendersIterationInfo solve_master(Highs & master, BendersIterationInfo info);
double calculate_solution_cost(Highs const & master, double subproblem_cost, std::set<HighsInt> const & master_variables, std::vector<double> const & master_values);
double calculate_solution_cost(Highs const & master, Highs const & subproblem, std::set<HighsInt> const & master_variables, std::vector<double> const & master_values);
BendersRet benders(HighsLp & base_problem, std::set<HighsInt> const & master_variables, std::vector<double> const & starting_point, double subproblem_lb, double eps=1e-3, int max_iter=1e2);


// BendersRet benders_loop(MultiBendersProblems & problems, std::set<HighsInt> const & master_variables, std::vector<double> const & starting_point, double eps, int max_iter);

inline double vecsum(std::vector<double> const & vec) {
  return std::accumulate(vec.begin(), vec.end(), 0.);
}

void add_vec_to_vec(std::vector<double> & base, NonZeroVector const & addition);

inline void zerovec(std::vector<double> & vec) {
  std::fill(vec.begin(), vec.end(), 0.);
}

inline std::vector<HighsInt> set_to_vector(std::set<HighsInt> const & set) {
  return {set.begin(), set.end()};
}

inline bool is_close(double UBD, double LBD, double eps) {
  double absgap = UBD-LBD;
  double relgap = UBD < kHighsInf ? (UBD-LBD)/(1+std::fabs(UBD)) : kHighsInf;
  // return absgap < 10*eps || relgap < 10*eps;
  return relgap <= 10*eps;
}

class MasterProblem {
  protected:
  double master_time = 0;
  Highs master {};
  bool error = false;
  int num_mu;
  void solve_problem_with_logging(Highs & problem);
  int starting_num_row = 0;
  static void add_cut_to_problem(Highs & problem, CutData const & cut, std::string const & name);
  public:
  virtual void pass_model(HighsModel const & model, int no_mu=1) {
    master.setOptionValue("output_flag", false); master.setOptionValue("log_to_console", false);
    master.passModel(model); num_mu = no_mu;  
    starting_num_row = model.lp_.num_row_;
    // master.setOptionValue("output_flag", true); master.setOptionValue("log_to_console", true);
  };
  virtual ~MasterProblem() {};
  virtual bool solve(double UBD, double LBD, double eps, double solution_cost) = 0;
  virtual void add_cut(CutData const & cut, int iter);
  virtual double getLBD() const { double lbd; master.getDualObjectiveValue(lbd); return lbd; } // TODO might not work for MILP?
  double get_master_time() const { return master_time; }
  virtual std::vector<double> getMasterValues() const { return master.getSolution().col_value; }
  std::vector<double> starting_point();
};

class BendersAlgorithm {
  public:
  enum GAP {ABSGAP, RELGAP};
  private:
  double LBD = -kHighsInf, UBD = kHighsInf;
  double eps;
  int max_iter;
  GAP gap_type;
  bool error = false;
  int iter = 0;
  protected:
  // bool signalize_error() { error = true; }
  public: 
  BendersAlgorithm(double eps=1e-3, int max_iter=500, GAP gap_type=ABSGAP) : eps(eps), max_iter(max_iter), gap_type(gap_type) {}
  virtual ~BendersAlgorithm() {};
  BendersRet virtual benders_loop(MultiBendersProblems & problems, std::set<HighsInt> const & master_variables,
                     std::vector<double> const & starting_point, MasterProblem & master_solver);
  
  struct SubproblemsResult { bool all_feasible; CutData cut; double subproblem_costs; double time; };
  SubproblemsResult solve_subproblems(std::vector<Highs> & subproblems, 
    std::vector<Highs> & feas_subproblems, std::set<HighsInt> const & master_variables, std::vector<double> const & master_values);
  double getLBD() const { return LBD; }
  double getUBD() const { return UBD; }
  double get_abs_gap() const { return UBD - LBD; }
  double get_rel_gap() const { return UBD == kHighsInf ? kHighsInf : (UBD-LBD)/(1 + std::fabs(UBD)); }
  // double is_close() const { return get_abs_gap() <= 10 * eps || get_rel_gap() <= 10 * eps;  }
  double is_gap_closed() const { return (gap_type == ABSGAP ? get_abs_gap() : get_rel_gap())<= eps; }
  bool was_error() const { return error; }
};

BendersRet benders_l_shaped(SmpsCoreStructure & core, StochasticTree & tree, 
  std::vector<double> const & starting_point, double subproblem_lb, MasterProblem & master_solver,
  double eps=1e-3, int max_iter=1e2, BendersAlgorithm::GAP gap_type = BendersAlgorithm::GAP::ABSGAP
);

class StandardMasterProblem : public MasterProblem {
  public:
  bool solve(double UBD, double LBD, double eps, double solution_cost); 
};


class ProximalIPMMasterProblem : public MasterProblem {
  int optim_steps;
  int increment_every_n_iter;
  int feas_iter_counter;
  double centring;
  bool in_proximal = false;
  std::vector<double> solution;
  public:
  ProximalIPMMasterProblem(int starting_optim_steps = 5, int increment_every_n_iter=2, double centring=1e-5):
    optim_steps(starting_optim_steps), increment_every_n_iter(increment_every_n_iter), feas_iter_counter(0), centring(centring) 
    {}
  // void pass_model(HighsModel const & model, int num_mu=1);
  bool solve(double UBD, double LBD, double eps, double solution_cost); 
  std::vector<double> getMasterValues() const {return in_proximal ? solution : MasterProblem::getMasterValues(); }
};

class PrimalDualMasterProblem : public MasterProblem {
  bool in_proximal = false;
  std::vector<double> solution;
  hipo::Solver::WorkingPoint working_point {};
  hipo::Model model {};
  double m_LBD = -kHighsInf;
  int mu_idx = -1;
  std::vector<bool> was_cut_objective {};
  double D;
  double recentring;
  bool dual_feas_start;
  double maxtol, opttol;
  public:
  PrimalDualMasterProblem(double D, double accuracy=1e-1, bool dual_feas_start = true, double maxtol=1.0, double opttol=1e-7)
    : D(D), recentring(1-accuracy), dual_feas_start(dual_feas_start), maxtol(maxtol), opttol(opttol) {}
  void pass_model(HighsModel const & model, int num_mu=1);
  bool solve(double UBD, double LBD, double eps, double solution_cost); 
  std::vector<double> getMasterValues() const {return in_proximal ? solution : MasterProblem::getMasterValues(); }
  virtual double getLBD() const { return m_LBD > -kHighsInf ? m_LBD : MasterProblem::getLBD(); } // TODO might not work for MILP?
};

class LevelSetMasterProblem : public MasterProblem {
  protected:
  Highs level_set_master {};
  bool in_level = false;
  int level_set_constraint = -1;
  virtual bool is_in_level(double UBD, double LBD, double eps) const = 0;
  public:
   void add_cut(CutData const & cut, int iter);
   void pass_model(HighsModel const & model, int num_mu=1);
   std::vector<double> getMasterValues() const { return (in_level ? level_set_master : master).getSolution().col_value; }
  
};

class LevelSetQpMasterProblem : public LevelSetMasterProblem {
  double gamma;
  double orig_gamma;
  double omega;
  double projected_improvement;
  int error_counter = 0;
  double prev_UBD = kHighsInf;
  //TODO what is the starting point is passed?
  bool is_in_level(double UBD, double LBD, double eps) const {
    return UBD < kHighsInf && LBD > -kHighsInf && !is_close(UBD, LBD, eps);
  }
  HighsHessian create_level_set_hessian(int num_master_variables, int num_mu) const;
  std::pair<NonZeroVector, double> create_distance_costs() const;
  public:
  LevelSetQpMasterProblem(double gamma, double omega) : gamma(gamma), orig_gamma(gamma), omega(omega) {}
   bool solve(double UBD, double LBD, double eps, double solution_cost); 
   void pass_model(HighsModel const & model, int num_mu=1);
};

class LevelSetIpmMasterProblem : public LevelSetMasterProblem {
  double gamma_l;
  double gamma_u;
  double recentring;
  bool is_in_level(double UBD, double LBD, double eps) const {
    return (UBD == kHighsInf) || !is_close(UBD, LBD, eps);
  }
  public:
  LevelSetIpmMasterProblem(double gamma_l, double gamma_u, double accuracy=1e-1): gamma_l(gamma_l), gamma_u(gamma_u), recentring(1-accuracy) {}
  bool solve(double UBD, double LBD, double eps, double solution_cost); 
  void pass_model(HighsModel const & model, int num_mu=1);
};
//TODO add vars at pass model?
//TODO master solver reset?
