import numpy as np
import os
import pickle

doc = "IntelligentSaveCommunication.txt"            
Nx = 5
dimension = 32
heads = 8
lr_rate = 0.01
innerlayer = 2

def clip(gradient, max_norm = 5.0):
    norme = np.linalg.norm(gradient)
    if norme > max_norm:
        gradient = gradient * (max_norm / norme)
    return gradient

class Tokenisation:
    def __init__(self, corpus):
        self.corpus = []
        liste_lettre = []
        for liste in corpus:
            self.corpus.extend(liste)
            liste_lettre.extend(liste)
        liste_lettre.extend(["<EOS>"])
        liste_lettre.extend(["<UNK>"])
        
        for _ in range(len(self.corpus)//10):
            if len(self.corpus) < 2:
                break
            dictionnaire = {}
            for i in range(len(self.corpus) - 1):
                paire = (self.corpus[i], self.corpus[i + 1])
                dictionnaire[paire] = dictionnaire.get(paire, 0) + 1
            if not dictionnaire:
                break
            best_paire = max(dictionnaire, key = dictionnaire.get)
            max_freq = dictionnaire[best_paire]
            if max_freq < 2:
                break
            copied_list = []
            i = 0
            while i < len(self.corpus):
                if i < len(self.corpus) - 1 and self.corpus[i] == best_paire[0] and self.corpus[i + 1] == best_paire[1]:
                    copied_list.append(f"{best_paire[0]}{best_paire[1]}")
                    i += 2
                else:
                    copied_list.append(self.corpus[i])
                    i += 1
            self.corpus = copied_list
        self.corpus.extend(liste_lettre)
        self.corpus = sorted(set(self.corpus), key = len, reverse = True)
        self.dictionnaire_token = {}
        self.index = 0
        for txt in self.corpus:
            self.dictionnaire_token[txt] = self.index
            self.index += 1

    def tokenize(self, texte):
        if all(element not in texte for element in self.dictionnaire_token):
            return [self.dictionnaire_token["<UNK>"]]
        liste_token = []
        if texte in self.dictionnaire_token:
            return [self.dictionnaire_token[texte]]
        i = 0
        while i < len(texte):
            for element in self.dictionnaire_token:
                if texte[i:].startswith(element):
                    i += len(element)
                    liste_token.append(self.dictionnaire_token[element])
                    break
            else:
                liste_token.append(self.dictionnaire_token["<UNK>"])
                i += 1
        return liste_token


class EmbeddingLayer:
    def __init__(self, vocab_size, dimension, lr_rate):
        self.lr_rate = lr_rate
        self.liste_token = []
        self.embeddings = np.random.randn(vocab_size, dimension)
              
    def forward(self, liste_token):
        self.liste_token = liste_token
        return np.array([self.embeddings[indice] for indice in self.liste_token])
    
    def backward(self, loss_grad):
        dL_dembeddings = np.zeros_like(self.embeddings)
        for i in range(len(loss_grad)):
            dL_dembeddings[self.liste_token[i]] += loss_grad[i]
        self.embeddings -= clip(dL_dembeddings) * self.lr_rate
    

class LayerNorm:
    def __init__(self, dimension, lr_rate):
        self.dimension = dimension
        self.gamma = np.random.randn(dimension)
        self.beta = np.random.randn(dimension)
        self.lr_rate = lr_rate
        self.mean = 1
        self.mu = 1
        self.Var_matrix = 1
        self.sigma = 1
        self.out = 1
        
    def forward(self, matrice):
        self.mean = np.mean(matrice, axis = 1, keepdims = True)
        self.mu = matrice - self.mean
        self.Var_matrix = np.var(matrice, axis = 1, keepdims = True)
        self.sigma = np.sqrt(self.Var_matrix + 1e-5)
        self.out = self.gamma * (self.mu / self.sigma) + self.beta
        return self.out
    
    def backward(self, loss_grad):
        direct_path = loss_grad * (self.gamma / self.sigma)
        indirect_path = loss_grad * (self.gamma / self.dimension) * np.sum(
            (1 / self.sigma) + (self.mu * self.mu / (self.sigma)**3),
            axis = 1, keepdims = True)
        dL_dX =  direct_path - indirect_path
        dL_dGamma = np.sum(loss_grad * (self.mu / self.sigma), axis = 0)
        dL_dBeta = np.sum(loss_grad, axis = 0)
        self.gamma -= clip(dL_dGamma) * self.lr_rate
        self.beta -= clip(dL_dBeta) * self.lr_rate
        return dL_dX
    
    
class ScaleDotAttention:
    def __init__(self, dimension, heads, lr_rate):
        self.lr_rate = lr_rate
        if dimension % heads:
            print("DimentionHeadDivisionError: dimention is not divisible by the number of heads")
            exit()    
        self.heads = heads
        self.dimentionperhead = dimension//heads
        self.W_QKVHeads = [(np.random.randn(self.dimentionperhead, self.dimentionperhead) * 0.1,
                            np.random.randn(self.dimentionperhead, self.dimentionperhead) * 0.1,
                            np.random.randn(self.dimentionperhead, self.dimentionperhead) * 0.1) for _ in range(heads)]
        self.W_O = np.random.randn(dimension, dimension) * 0.1
        self.head_matrix = []
        self.embedded_matrice = []
        self.head_matrix_part = []
        self.Query = []
        self.Key = []
        self.DotQKsqrt = []
        self.matricesoft = []
        self.Value = []
        self.matricehead = []
        self.matriceheadsres = []
        self.matriceconc = []
        self.out = []
    
    def QueryKeyMult(self, head_matrix_part, nb_head):
        self.head_matrix_part.append(head_matrix_part)
        self.Query.append(head_matrix_part @ self.W_QKVHeads[nb_head][0])
        self.Key.append(np.transpose(head_matrix_part @ self.W_QKVHeads[nb_head][1]))
        self.DotQKsqrt.append((self.Query[-1] @ self.Key[-1])/np.sqrt(self.dimentionperhead))
        self.matricesoft.append(np.array([np.exp(x - np.max(x)) / np.exp(x - np.max(x)).sum() for x in self.DotQKsqrt[-1]]))
        self.Value.append(head_matrix_part @ self.W_QKVHeads[nb_head][2])
        self.matricehead.append(self.matricesoft[-1] @ self.Value[-1])
        return self.matricehead[-1]
    
    def forward(self, embedded_matrice):
        self.embedded_matrice = embedded_matrice
        self.head_matrix_part = []
        self.Query = []
        self.Key = []
        self.DotQKsqrt = []
        self.matricesoft = []
        self.Value = []
        self.matricehead = []
        self.matriceheadsres = []
        self.matriceconc = []
        self.out = []
        self.head_matrix = np.array_split(self.embedded_matrice, self.heads, axis = 1)
        self.matriceheadsres = [self.QueryKeyMult(self.head_matrix[nb_head], nb_head) for nb_head in range(self.heads)]
        self.matriceconc = np.concatenate(self.matriceheadsres, axis = 1)
        self.out = self.matriceconc @ self.W_O
        return self.out
    
    def backward(self, loss_grad):
        dL_dW_O = np.transpose(self.matriceconc).dot(loss_grad)
        dL_dmatriceconc = loss_grad.dot(np.transpose(self.W_O))
        dL_dmatriceheadsres = np.array_split(dL_dmatriceconc, self.heads, axis = 1)
        dL_dmatricehead = []
        dL_dValue = []
        dL_dmatricesoft = []
        dL_dDotQKsqrt = []
        dL_dKey = []
        dL_dQuery = []
        dL_dW_QKVHeads = []
        dL_dhead_matrix_part = []
        for nb_head in range(self.heads):
            dL_dmatricehead.append(dL_dmatriceheadsres[nb_head])
            dL_dValue.append(np.transpose(self.matricesoft[nb_head]).dot(dL_dmatricehead[-1]))
            dL_dmatricesoft.append(dL_dmatricehead[-1].dot(np.transpose(self.Value[nb_head])))
            dL_dDotQKsqrt.append(self.matricesoft[nb_head] * (dL_dmatricesoft[-1] - np.sum((self.matricesoft[nb_head] * dL_dmatricesoft[-1]), axis = 1, keepdims = True)))
            dL_dKey.append(np.transpose(np.transpose(self.Query[nb_head]).dot(dL_dDotQKsqrt[-1])) / np.sqrt(self.dimentionperhead))
            dL_dQuery.append(dL_dDotQKsqrt[-1].dot(np.transpose(self.Key[nb_head])) / np.sqrt(self.dimentionperhead))
            dL_dW_QKVHeads.append((np.transpose(self.head_matrix_part[nb_head]).dot(dL_dQuery[-1]),
                                   np.transpose(self.head_matrix_part[nb_head]).dot(dL_dKey[-1]),
                                   np.transpose(self.head_matrix_part[nb_head]).dot(dL_dValue[-1])))
            dL_dhead_matrix_part.append(dL_dQuery[-1].dot(np.transpose(self.W_QKVHeads[nb_head][0])) + dL_dKey[-1].dot(np.transpose(self.W_QKVHeads[nb_head][1])) + dL_dValue[-1].dot(np.transpose(self.W_QKVHeads[nb_head][2])))
        dL_dembedded_matrice = np.concatenate(dL_dhead_matrix_part, axis = 1)
        self.W_O -= clip(dL_dW_O) * self.lr_rate
        for nb_head in range(self.heads):
            self.W_QKVHeads[nb_head] = (self.W_QKVHeads[nb_head][0] - clip(dL_dW_QKVHeads[nb_head][0]) * self.lr_rate, self.W_QKVHeads[nb_head][1] - clip(dL_dW_QKVHeads[nb_head][1]) * self.lr_rate, self.W_QKVHeads[nb_head][2] - clip(dL_dW_QKVHeads[nb_head][2]) * self.lr_rate)
        return dL_dembedded_matrice
    
   
class NeuralNetwork:
    def __init__(self, dimension, innerlayer, lr_rate):
        self.lr_rate = lr_rate
        self.input_size = dimension
        self.innerlayer = innerlayer
        self.hidden_layers = [dimension * 4] * innerlayer
        self.output_size = dimension
        self.Weight = []
        self.Biases = []
        self.Weight.append(np.random.randn(dimension, self.hidden_layers[0]) * 0.1)
        self.Biases.append(np.zeros((1, self.hidden_layers[0])))
        for i in range(self.innerlayer - 1):
            self.Weight.append(np.random.randn(self.hidden_layers[i], self.hidden_layers[i + 1]) * 0.1)
            self.Biases.append(np.zeros((1, self.hidden_layers[i + 1])))
        self.Weight.append(np.random.randn(self.hidden_layers[-1], dimension) * 0.1)
        self.Biases.append(np.zeros((1, dimension)))
        self.layers = []
            
    def forward(self, inputs):
        self.layers = [inputs]
        self.layers.append(np.dot(self.layers[-1], self.Weight[0]) + self.Biases[0])
        for i in range(self.innerlayer):
            self.layers.append(np.dot(self.layers[-1] * (self.layers[-1] > 0), self.Weight[i + 1]) + self.Biases[i + 1])
        return self.layers[-1]
    
    def backward(self, loss_grad):
        dL_dBiases = []
        dL_dWeight = []
        dL_dX = []
        dL_dBiases.insert(0, np.sum(loss_grad, axis = 0))
        dL_dWeight.insert(0, np.transpose(self.layers[-2] * (self.layers[-2] > 0)).dot(loss_grad))
        dL_dX.insert(0, loss_grad.dot(np.transpose(self.Weight[-1])))
        loss_grad = dL_dX[0]
        for i in range(self.innerlayer):
            loss_grad = dL_dX[0] * (self.layers[-i-2] > 0)
            if i != self.innerlayer - 1:
                entree = self.layers[-i-3] * (self.layers[-i-3] > 0)
            else:
                entree = self.layers[-i-3]
            dL_dBiases.insert(0, np.sum(loss_grad, axis = 0))
            dL_dWeight.insert(0, np.transpose(entree).dot(loss_grad))
            dL_dX.insert(0, loss_grad.dot(np.transpose(self.Weight[-i-2])))
        for i in range(len(dL_dWeight)):
            self.Weight[i] -= clip(dL_dWeight[i]) * self.lr_rate
            self.Biases[i] -= clip(dL_dBiases[i]) * self.lr_rate
        return dL_dX[0]


class Transformeur:
    def __init__(self, dimension, heads, innerlayer, lr_rate):
        self.Layernormalisation_1 = LayerNorm(dimension, lr_rate)
        self.Attention = ScaleDotAttention(dimension, heads, lr_rate)
        self.Layernormalisation_2 = LayerNorm(dimension, lr_rate)
        self.Neuronal = NeuralNetwork(dimension, innerlayer, lr_rate)
        
    def forward(self, vecteur):
        vecteur_LN1 = self.Layernormalisation_1.forward(vecteur)
        vecteur_ATT = self.Attention.forward(vecteur_LN1)
        Combined_Vector_1 = vecteur + vecteur_ATT
        vecteur_LN2 = self.Layernormalisation_2.forward(Combined_Vector_1)
        vecteur_NEU = self.Neuronal.forward(vecteur_LN2)
        Combined_Vector_2 = Combined_Vector_1 + vecteur_NEU
        return Combined_Vector_2
    
    def backward(self, loss_grad):
        dL_dvecteur_LN2 = self.Neuronal.backward(loss_grad)
        dL_dCombined_Vector_1 = self.Layernormalisation_2.backward(dL_dvecteur_LN2) + loss_grad
        dL_dvecteur_LN1 = self.Attention.backward(dL_dCombined_Vector_1)
        dL_dvecteur = self.Layernormalisation_1.backward(dL_dvecteur_LN1) + dL_dCombined_Vector_1
        return dL_dvecteur
    

class Generative_Pretrained_Transformer:
    def __init__(self, Nx, dimension, heads, innerlayer, lr_rate):
        self.TransformeurObject = [Transformeur(dimension, heads, innerlayer, lr_rate) for _ in range(Nx)]
        self.Nx = Nx
        self.dimension = dimension
        self.heads = heads
        self.innerlayer = innerlayer
        self.lr_rate = lr_rate
        self.corpus = ["Le Petit Bacchus malade ou Autoportrait en Bacchus est un tableau exécuté par Michelangelo Merisi dit le Caravage, probablement en 1593 voire en 1594, et conservé à Rome dans la galerie Borghèse. Réalisée au début de sa période romaine alors qu'il est âgé d'une vingtaine d'années, il s'agit de l'une des toutes premières œuvres répertoriées du peintre lombard. <EOS>",
                       "Le tableau est généralement considéré comme un autoportrait réalisé à l'aide d'un miroir. Il représente en demi-figure un jeune garçon habillé en Bacchus, associé à des éléments de nature morte. Le teint jaunâtre du personnage, ainsi que certains éléments perceptibles sur les traits de son visage, font penser que le jeune Merisi a pu se représenter malade — peut-être de la malaria — ou convalescent : c'est en tout cas l'avis de l'historien de l'art Roberto Longhi qui, en 1927, réattribue l'œuvre au peintre lombard et la nomme au passage Il Bacchino malato en italien. Qu'on considère le Bacchus comme malade ou non, il existe diverses interprétations possibles du tableau et de son personnage central. <EOS>",
                       "Aucun commanditaire n'est connu pour ce tableau de chevalet, dont il est présumé qu'il a été réalisé alors que le jeune peintre travaillait dans l'atelier du Cavalier d'Arpin : c'est justement lui qui en est le premier propriétaire connu, mais qui doit s'en séparer en 1607 au profit de la famille Borghese, qui le conserve depuis dans ses collections. <EOS>",
                       "Le thème de Bacchus est traité à deux reprises par Caravage : d'une part dans cette œuvre de jeunesse, d'autre part dans un tableau un peu plus tardif conservé à la galerie des Offices de Florence. <EOS>",
                       "Le Cavalier d'Arpin, peintre et directeur de l'atelier où travaillait le jeune Merisi, semble avoir été le premier propriétaire de la toile avant que le cardinal Borghèse s'en empare en 1607. <EOS>",
                       "Le tableau est réalisé au début de la période romaine de Michelangelo Merisi, qui quitte sa Lombardie natale pour arriver dans la cité papale dans la première moitié des années 1590, peut-être vers 1591 ou 1592. C'est une époque difficile pour lui, qui ne s'est pas encore fait un nom dans le milieu artistique et s'efforce de peindre des tableaux « pour vendre », c'est-à-dire de petit format, contrairement à la tendance romaine de l'époque qui favorise la production de vastes fresques d'histoire (religieuse ou profane). Son contemporain Giulio Mancini dit de ces premiers tableaux qu'ils sont « sans sujet », proches de la peinture de genre et du portrait informel. <EOS>",
                       "Plusieurs hypothèses sont soulevées quant au moment et à l'endroit précis de la composition de ce tableau, mais il est fort probable qu'il a été réalisé dans l'atelier de Giuseppe Cesari, dit le Cavalier d'Arpin, où travaille alors Caravage. Cette information est connue parce que les archives montrent que Le Petit Bacchus malade fait partie d'une saisie judiciaire des biens du Cavalier en 1607 et passe alors dans la collection du cardinal Scipione Borghese, tout comme le Jeune garçon à la corbeille de fruits et une nature morte de fruits. Dès lors, l'œuvre ne quitte plus jamais la collection Borghèse ; elle est déposée dans la villa Borghèse en 1891. <EOS>",
                       "L'appartenance initiale du tableau à la collection du Cavalier d'Arpin peut donc signifier que le Cavalier en a été le commanditaire ou l'acheteur, mais aucun élément ne le prouve — ni même ne prouve qu'il ait jamais existé de commanditaire. En 2011, le chercheur Maurizio Marini propose une hypothèse inédite à partir d'une étude des manuscrits de Mancini : l'œuvre aurait initialement appartenu non pas à Cesari mais à Constantino Spada, un marchand de tableaux romain. <EOS>",
                       "Un consensus est désormais établi dans la communauté des chercheurs pour fixer la date probable de création vers 1593, ou 1594 au plus. <EOS>",
                       "L'historien de l'art Roberto Longhi réattribue en 1927 la toile du Petit Bacchus au Caravage. <EOS>",
                       "Le titre du tableau est variable : fréquemment appelé Autoportrait en Bacchus dans la littérature anglophone, il est plus connu sous le titre Le Petit Bacchus malade en français, ce qui est la traduction directe de l'italien Il Bacchino malato. Ce dernier titre provient de l'analyse fondamentale de Roberto Longhi, éminent spécialiste de Caravage, qui rend le tableau au peintre dans un article de février 1927 en ces termes : « Aujourd’hui, je puis [le] présenter comme un authentique Caravage juvénile ». Il lui donne au passage ce titre de Bacchino malato en constatant que le teint « excessivement jaune » du personnage doit s'expliquer par la maladie, faisant écho à la mauvaise santé du peintre qui est apparemment hospitalisé au tournant de 1593-1594. Longhi l'interprète ainsi, s'appuyant sur les témoignages d'époque des biographes Bellori et Mancini : « On dirait qu’il vient de sortir d'une fièvre paludéenne, que dénoncent d'ailleurs les lèvres d'un ton de giroflée décoloré ». <EOS>",
                       "Comme le montre l'historien de l'art Aldo De Rinaldis en 1935, l'attribution du tableau subit au fil du temps de fréquents allers et retours : un catalogue des œuvres de la collection Borghèse en 1760 nomme correctement Caravage comme l'auteur du tableau, mais ensuite il y a confusion avec Louis Carrache, puis l'attribution revient au peintre lombard mais passe à Tiarini en 1888 et enfin à Pietro Paolo Bonzi en 1893 — sans doute à cause d'un autre tableau produit par ce dernier sur un thème semblable. Finalement, malgré des doutes stylistiques exprimés par divers experts jusque dans les années 1950, l'attribution au Caravage initialement proposée par Longhi finit par ne plus faire débat. <EOS>"]
        self.Token = Tokenisation(self.corpus)
        self.vocab_size = len(self.Token.dictionnaire_token)
        self.Embedding = EmbeddingLayer(self.vocab_size, dimension, lr_rate)
        self.Layernormalisation_n = LayerNorm(self.dimension, self.lr_rate)
        self.W_out = np.random.randn(dimension, self.vocab_size) * 0.1
        self.matrice_phrase = []
        self.out = []
        
    def forward(self, sentence, temperature = 1.0):
        vecteur = [self.Embedding.forward(self.Token.tokenize(str(sentence)))]
        for Nx in range(self.Nx):
            vecteur.append(self.TransformeurObject[Nx].forward(vecteur[-1]))
        self.matrice_phrase = self.Layernormalisation_n.forward(vecteur[-1])
        logits = self.matrice_phrase @ self.W_out
        self.out = np.array([np.exp(x - np.max(x)) / np.exp(x - np.max(x)).sum() for x in logits])
        logits_generation = logits[-1] / temperature
        probs_generation = np.exp(logits_generation - np.max(logits_generation))
        probs_generation = probs_generation / probs_generation.sum()
        mot_choisi = np.random.choice(self.vocab_size, p = probs_generation)
        transcription = list(self.Token.dictionnaire_token.keys())[list(self.Token.dictionnaire_token.values()).index(mot_choisi)]
        return transcription
    
    def train(self, epochs):
        for i in range(epochs):
            for phrase in self.corpus:
                self.forward(phrase)
                liste_token = self.Token.tokenize(str(phrase))
                y_true = liste_token[1:]
                self.backward(y_true)
            if i * 100 / epochs % 1 == 0:
                print(i * 100 / epochs)
        
    def backward(self, y_true):
        out_tronque = self.out[:-1]
        n_mots = out_tronque.shape[0]
        Y = np.zeros_like(out_tronque)
        Y[np.arange(n_mots), y_true] = 1
        dL_dlogits = out_tronque - Y
        dL_dlogits = np.vstack([dL_dlogits, np.zeros((1, self.vocab_size))])
        dL_dW_out = np.transpose(self.matrice_phrase) @ dL_dlogits
        dL_dx = dL_dlogits @ np.transpose(self.W_out)
        self.W_out -= clip(dL_dW_out) * self.lr_rate
        loss_grad = self.Layernormalisation_n.backward(dL_dx)
        for Nx in range(self.Nx):
            loss_grad = self.TransformeurObject[self.Nx - Nx - 1].backward(loss_grad)
        self.Embedding.backward(loss_grad)
        
        
class IntelligentSaveCommunication:
    def __init__(self, doc):
        self.doc = doc
        
    def exist(self):
        return os.path.exists(self.doc) and os.path.getsize(self.doc) > 0
    
    def write(self, objet):
        with open(self.doc, "wb") as f:
            pickle.dump(objet, f)

    def read(self):
        with open(self.doc, "rb") as f:
            return pickle.load(f)
        
ISC = IntelligentSaveCommunication(doc)

if ISC.exist():
    GPT = ISC.read()
    GPT.train(1)
    ISC.write(GPT)
else:
    GPT = Generative_Pretrained_Transformer(Nx, dimension, heads, innerlayer, lr_rate)
    GPT.train(1)
    ISC.write(GPT)
        
phrase = "Le Petit Bacchus"
for i in range(100):
    mot = GPT.forward(phrase, temperature = 1)
    if "<EOS>" in phrase + f"{mot}":
        break
    else:
        phrase += f"{mot}"
print(phrase)