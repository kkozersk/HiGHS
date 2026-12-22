// #include <Highs.h>
#include <highs/benders/Benders.h>
#include <iostream>
#include <string>
#include <cstdlib>
#include <unistd.h>
const int max_iters = 5000;

int main(int argc, char**  argv) {
  if (argc < 9) {
    std::cerr << "Usage: "<< argv[0] << argc << " [algorithm] [eps] [logfile] [corefile] [stochfile] [timefile] [testname] [subproblem lb]" << std::endl;
    return 1;
  }
  std::string algorithm = argv[1];
  double eps = std::stod(argv[2]);
  std::string logfile = argv[3];
  std::string corefile = argv[4];
  std::string stochfile = argv[5];
  std::string timefile = argv[6];
  std::string note = argv[7];
  double sub_lb = std::stod(argv[8]);
  double D;
  if (algorithm == "pd")
	  if (argc < 10) {
		std::cerr << "Usage for the PD algorithm: "<< argv[0] << argc << " pd [eps] [logfile] [corefile] [stochfile] [timefile] [testname] [subproblem lb] [D]" << std::endl;
		return 1;
	  }
 	 else D = std::stod(argv[9]); 

  Highs highs;
  auto core_and_tree = build_stochastic_tree(corefile, timefile, stochfile);
  MasterProblem * master;
  if (algorithm == "standard") { master = new StandardMasterProblem(); }
  else if (algorithm == "qp")  { master = new LevelSetQpMasterProblem(); }
  else if (algorithm == "pd")  { master = new PrimalDualMasterProblem(D); }
  else if (algorithm == "ipm") { master = new LevelSetIpmMasterProblem(); }
  else { assert (1==0); }
  auto res = benders_l_shaped(core_and_tree.first, core_and_tree.second, {}, sub_lb, *master, eps, max_iters, BendersAlgorithm::GAP::RELGAP);
  res.note(-kHighsInf, note, logfile);

  delete master;
  return 0;
}

