# -*- coding: utf-8 -*-
"""
Created on Mon Jul 26 14:08:31 2021

@author: zcjzct
"""
import numpy as np

class Graph(object):
    def __init__(self, AdjMatrix, DirectedFlag=0):
        self.minEdgeBegin=0
        self.minEdgeEnd=0
        self.minvalue =0
        self.AdjMatrix = AdjMatrix
        self.DirectedFlag=DirectedFlag
        self.nodenum = self.get_nodenum()
        self.edgenum = self.get_edgenum()

    def get_nodenum(self):
        return self.AdjMatrix.shape[0]

    def get_edgenum(self):
        if self.DirectedFlag==0:
            count = np.sum(self.AdjMatrix != 0)/2
        else:
            count = np.sum(self.AdjMatrix != 0)
        self.minvalue = np.min(self.AdjMatrix[self.AdjMatrix != 0])
        min_index = np.where(self.AdjMatrix == self.minvalue)
        self.minEdgeBegin=min_index[0][0]
        self.minEdgeEnd=min_index[1][0]
        return count

    def prim(self):
        if self.nodenum <= 0 or self.edgenum < self.nodenum - 1:
            return []
        primList = [[self.minEdgeBegin,self.minEdgeEnd,self.minvalue]]
        selected_node = [self.minEdgeBegin,self.minEdgeEnd]
        candidate_node = list(range(self.nodenum))
        candidate_node.remove(self.minEdgeBegin)
        candidate_node.remove(self.minEdgeEnd)
        while len(candidate_node) > 0:
            computArray=self.AdjMatrix[selected_node,:][:,candidate_node]
            if computArray.ndim==1:
                computArray=computArray[np.newaxis,:]
            minweight = np.min(computArray)
            minweight_index = np.where(computArray == minweight)
            begin=selected_node[minweight_index[0][0]]
            end=candidate_node[minweight_index[1][0]]
            primList.append([begin, end, minweight])
            selected_node.append(end)
            candidate_node.remove(end)
        return primList
    
    def Hamilton(self):
        if self.nodenum <= 0 or self.edgenum < self.nodenum - 1:
            return []
        HamiltonList = [[self.minEdgeBegin,self.minEdgeEnd,self.minvalue]]
        candidate_node = list(range(self.nodenum))
        candidate_node.remove(self.minEdgeBegin)
        candidate_node.remove(self.minEdgeEnd)
        current_node=self.minEdgeEnd
        while len(candidate_node) > 0:
            computArray=self.AdjMatrix[current_node][candidate_node]
            minweight = np.min(computArray)
            minweight_index = np.where(computArray == minweight)
            end=candidate_node[minweight_index[0][0]]
            HamiltonList.append([current_node, end, minweight])
            current_node=end
            candidate_node.remove(end)
        return HamiltonList
