def test_empty(client,monkeypatch):
    monkeypatch.setenv('CHAT_MODEL','offline')
    assert client.get('/api/status').json()=={'state':'uninitialized','libraries':[]}
    k=client.post('/api/kb',json={'name':'A'}).json()['id']
    state=client.get('/api/kb/'+k).json()
    assert not state['active'] and not state['draft']['ontology']
    assert state['state']=='uninitialized' and not state['draft']['documents']
    assert not state['draft']['graph']['entities'] and not state['jobs']
    answer=client.post('/api/kb/'+k+'/query',json={'question':'x'}).json()
    assert answer['version'] is None and '发布' in answer['answer']


def definition(x='a',y='b',edge='r'):
    return {'name':x,'types':[{'id':x,'name':x.upper(),'properties':[{'id':'p','name':'P','kind':'number','default':3,'minimum':1,'unique':True}]},{'id':y,'name':y.upper()}], 'relations':[{'id':edge,'name':edge.upper(),'source':x,'target':y,'cardinality':'one-one'}]}

def new(client):
    return '/api/kb/'+client.post('/api/kb',json={'name':'A'}).json()['id']

def test_ontology(client):
    path=new(client)+'/ontology'
    data={'revision':0,'ontology':definition()}
    assert client.put(path,json=data).status_code==200
    assert client.put(path,json=data).status_code==409
    assert client.post(path+'/approve',json={'revision':1}).json()['ontology_version']
    data['ontology']['relations'][0]['source']='bad'
    assert client.post(path+'/validate',json=data['ontology']).status_code==422
    data['ontology']['relations']=[]
    data['ontology']['types'][0]['properties'][0]['default']=0
    assert client.post(path+'/validate',json=data['ontology']).status_code==422
