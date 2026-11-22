from abc import ABC, abstractmethod

class DynamicsSolver(ABC):
    
    #require all child classes of DynamicsSolver (Solver2D, Solver3D) to have a derivative method
    #derivatives method takes in forces and moments and converts them to accelerations and angular accelerations
    #TODO implement in planar.py and spatial.py
    @abstractmethod
    def derivative():
        pass